# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Train a model on a dataset.

Usage:
    $ yolo mode=train model=yolo11n.pt data=coco8.yaml imgsz=640 epochs=100 batch=16
"""

import gc
import math
import os
import subprocess
import time
import warnings
from copy import copy, deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import distributed as dist
from torch import nn, optim

from ultralytics import __version__
from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.data.utils import check_cls_dataset, check_det_dataset
from ultralytics.nn.tasks import attempt_load_one_weight, attempt_load_weights
from ultralytics.optim import MuSGD
from ultralytics.utils import (
    DEFAULT_CFG,
    LOCAL_RANK,
    LOGGER,
    RANK,
    TQDM,
    YAML,
    callbacks,
    clean_url,
    colorstr,
    emojis,
)
from ultralytics.utils.autobatch import check_train_batch_size
from ultralytics.utils.checks import check_amp, check_file, check_imgsz, check_model_file_from_stem, print_args
from ultralytics.utils.dist import ddp_cleanup, generate_ddp_command
from ultralytics.utils.files import get_latest_run
from ultralytics.utils.timedebug import TimeDebug
from ultralytics.utils.torch_utils import (
    MODEL_SCALE_ALIASES,
    TORCH_2_4,
    EarlyStopping,
    ModelEMA,
    autocast,
    convert_optimizer_state_dict_to_fp16,
    init_seeds,
    one_cycle,
    prepare_model_for_checkpoint,
    sanitize_checkpoint_train_args,
    select_device,
    strip_optimizer,
    torch_distributed_zero_first,
    unset_deterministic,
)


class BaseTrainer:
    """
    A base class for creating trainers.

    This class provides the foundation for training YOLO models, handling the training loop, validation, checkpointing,
    and various training utilities. It supports both single-GPU and multi-GPU distributed training.

    Attributes:
        args (SimpleNamespace): Configuration for the trainer.
        validator (BaseValidator): Validator instance.
        model (nn.Module): Model instance.
        callbacks (defaultdict): Dictionary of callbacks.
        save_dir (Path): Directory to save results.
        wdir (Path): Directory to save weights.
        last (Path): Path to the last checkpoint.
        best (Path): Path to the best checkpoint.
        save_period (int): Save checkpoint every x epochs (disabled if < 1).
        batch_size (int): Batch size for training.
        epochs (int): Number of epochs to train for.
        start_epoch (int): Starting epoch for training.
        device (torch.device): Device to use for training.
        amp (bool): Flag to enable AMP (Automatic Mixed Precision).
        scaler (amp.GradScaler): Gradient scaler for AMP.
        data (str): Path to data.
        ema (nn.Module): EMA (Exponential Moving Average) of the model.
        resume (bool): Resume training from a checkpoint.
        lf (nn.Module): Loss function.
        scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.
        best_fitness (float): The best fitness value achieved.
        fitness (float): Current fitness value.
        loss (float): Current loss value.
        tloss (float): Total loss value.
        loss_names (list): List of loss names.
        csv (Path): Path to results CSV file.
        metrics (dict): Dictionary of metrics.
        plots (dict): Dictionary of plots.

    Methods:
        train: Execute the training process.
        validate: Run validation on the test set.
        save_model: Save model training checkpoints.
        get_dataset: Get train and validation datasets.
        setup_model: Load, create, or download model.
        build_optimizer: Construct an optimizer for the model.

    Examples:
        Initialize a trainer and start training
        >>> trainer = BaseTrainer(cfg="config.yaml")
        >>> trainer.train()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """
        Initialize the BaseTrainer class.

        Args:
            cfg (str, optional): Path to a configuration file.
            overrides (dict, optional): Configuration overrides.
            _callbacks (list, optional): List of callback functions.
        """
        self.args = get_cfg(cfg, overrides)
        self.check_resume(overrides)
        self.device = select_device(self.args.device, self.args.batch)
        # Update "-1" devices so post-training val does not repeat search
        self.args.device = os.getenv("CUDA_VISIBLE_DEVICES") if "cuda" in str(self.device) else str(self.device)
        self.validator = None
        self.metrics = None
        self.plots = {}
        init_seeds(self.args.seed + 1 + RANK, deterministic=self.args.deterministic)

        # Dirs
        self.save_dir = get_save_dir(self.args)
        self.args.name = self.save_dir.name  # update name for loggers
        self.wdir = self.save_dir / "weights"  # weights dir
        if RANK in {-1, 0}:
            self.wdir.mkdir(parents=True, exist_ok=True)  # make dir
            self.args.save_dir = str(self.save_dir)
            YAML.save(self.save_dir / "args.yaml", vars(self.args))  # save run args
        self.last, self.best = self.wdir / "last.pt", self.wdir / "best.pt"  # checkpoint paths
        self.save_period = self.args.save_period

        # TimeDebug: per-step training pipeline timing (enabled via `timedebug=True`)
        # Only active on rank 0 / single-GPU to avoid DDP file conflicts
        self.td = TimeDebug(
            enabled=getattr(self.args, "timedebug", False) and RANK in {-1, 0},
            device=self.device,
        )
        self.td.open(
            self.save_dir,
            meta={
                "model": self.args.model,
                "device": str(self.device),
                "imgsz": self.args.imgsz,
                "batch": self.args.batch,
                "workers": self.args.workers,
            },
        )

        self.batch_size = self.args.batch
        self.epochs = self.args.epochs or 100  # in case users accidentally pass epochs=None with timed training
        self.start_epoch = 0
        if RANK == -1:
            print_args(vars(self.args))

        # Device
        if self.device.type in {"cpu", "mps"}:
            self.args.workers = 0  # faster CPU training as time dominated by inference, not dataloading

        # Model and Dataset
        self.model = check_model_file_from_stem(self.args.model)  # add suffix, i.e. yolo11n -> yolo11n.pt
        with self.td.span("init.get_dataset", sync_cuda=False):
            with torch_distributed_zero_first(LOCAL_RANK):  # avoid auto-downloading dataset multiple times
                self.data = self.get_dataset()

        self.ema = None

        # Optimization utils init
        self.lf = None
        self.scheduler = None

        # Epoch level metrics
        self.best_fitness = None
        self.fitness = None
        self.loss = None
        self.tloss = None
        self.loss_names = ["Loss"]
        self.csv = self.save_dir / "results.csv"
        if RANK in {-1, 0} and self.csv.exists() and not self.args.resume:
            self.csv.unlink()  # remove stale CSV to prevent data appending on re-train with exist_ok=True
        self.plot_idx = [0, 1, 2]

        # HUB
        self.hub_session = None

        # Callbacks
        self.callbacks = _callbacks or callbacks.get_default_callbacks()
        if RANK in {-1, 0}:
            callbacks.add_integration_callbacks(self)

        self._checkpoint_written = False
        self.train_time_start = None  # 防御性哨兵：在 _do_train 中赋值

    def add_callback(self, event: str, callback):
        """Append the given callback to the event's callback list."""
        self.callbacks[event].append(callback)

    def set_callback(self, event: str, callback):
        """Override the existing callbacks with the given callback for the specified event."""
        self.callbacks[event] = [callback]

    def run_callbacks(self, event: str):
        """Run all existing callbacks associated with a particular event."""
        for callback in self.callbacks.get(event, []):
            callback(self)

    def train(self):
        """Allow device='', device=None on Multi-GPU systems to default to device=0."""
        if isinstance(self.args.device, str) and len(self.args.device):  # i.e. device='0' or device='0,1,2,3'
            world_size = len(self.args.device.split(","))
        elif isinstance(self.args.device, (tuple, list)):  # i.e. device=[0, 1, 2, 3] (multi-GPU from CLI is list)
            world_size = len(self.args.device)
        elif self.args.device in {"cpu", "mps"}:  # i.e. device='cpu' or 'mps'
            world_size = 0
        elif torch.cuda.is_available():  # i.e. device=None or device='' or device=number
            world_size = 1  # default to device 0
        else:  # i.e. device=None or device=''
            world_size = 0

        # Run subprocess if DDP training, else train normally
        if world_size > 1 and "LOCAL_RANK" not in os.environ:
            # Argument checks
            if self.args.rect:
                LOGGER.warning("'rect=True' is incompatible with Multi-GPU training, setting 'rect=False'")
                self.args.rect = False
            if self.args.batch < 1.0:
                LOGGER.warning(
                    "'batch<1' for AutoBatch is incompatible with Multi-GPU training, setting default 'batch=16'"
                )
                self.args.batch = 16

            # Command
            cmd, file = generate_ddp_command(world_size, self)
            try:
                LOGGER.info(f"{colorstr('DDP:')} debug command {' '.join(cmd)}")
                subprocess.run(cmd, check=True)
            except Exception as e:
                raise e
            finally:
                ddp_cleanup(self, str(file))

        else:
            self._do_train(world_size)

    def _setup_scheduler(self):
        """Initialize training learning rate scheduler."""
        if self.args.cos_lr:
            self.lf = one_cycle(1, self.args.lrf, self.epochs)  # cosine 1->hyp['lrf']
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf  # linear
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def _resolve_find_unused_parameters(self) -> bool:
        """DDP find_unused_parameters auto-inference based on trainer type."""
        fup = getattr(self.args, 'find_unused_parameters', None)
        if fup is not None:
            return bool(fup)
        # MultiModal/RTDETRMM default False (filling strategy guarantees all params used)
        cls_name = type(self).__name__
        if any(k in cls_name for k in ('MultiModal', 'RTDETRMM')):
            return False
        return True  # Standard YOLO safe fallback

    def _setup_ddp(self, world_size):
        """Initialize and set the DistributedDataParallel parameters for training."""
        torch.cuda.set_device(RANK)
        self.device = torch.device("cuda", RANK)
        # LOGGER.info(f'DDP info: RANK {RANK}, WORLD_SIZE {world_size}, DEVICE {self.device}')
        os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"  # set to enforce timeout
        dist.init_process_group(
            backend="nccl" if dist.is_nccl_available() else "gloo",
            timeout=timedelta(seconds=10800),  # 3 hours
            rank=RANK,
            world_size=world_size,
        )

    def _resolve_freeze_names(self) -> tuple[list[str], list[str]]:
        """把 args.freeze 解析成 ``(前缀列表, 子串列表)``，二者任一命中即冻结。

        支持任意混用：
        - int                      冻结前 n 层（保持原行为）
        - 层位置 / 位置列表         [0, 10] -> 前缀 model.0. / model.10.
        - 子模块路径（索引开头）     "0.vit.blocks.0" -> 前缀 model.0.vit.blocks.0.
        - 模块类名                 "DINOv3ViT" / "C2PSA" -> 该类所有实例的参数前缀
        - 参数名子串               "ls1" / ".mlp" / "norm1.weight" -> 子串匹配
        ".dfl" 始终冻结（子串）。索引/类名用前缀匹配，避免 "model.1." 误伤 "model.11."。
        注意：int / 索引 / 子模块路径里的数字是模型层**位置**（named_parameters 的 model.N），
        多输出主干后面的层位置 = YAML 索引 - 4。
        """
        arg = self.args.freeze
        if arg is None:
            entries: list = []
        elif isinstance(arg, int):
            entries = list(range(arg))
        elif isinstance(arg, (list, tuple)):
            entries = list(arg)
        else:
            entries = [arg]
        prefixes: list[str] = []
        substrings = [".dfl"]  # always freeze these layers
        class_names = []
        for x in entries:
            if isinstance(x, int):
                prefixes.append(f"model.{x}.")
            else:
                x = str(x)
                if x.split(".", 1)[0].isdigit():  # 以层索引开头 -> 锚定为子模块路径前缀
                    prefixes.append(f"model.{x}.")
                elif x[:1].isupper():  # 大写开头 -> 模块类名
                    class_names.append(x)
                else:  # 其他 -> 参数名子串
                    substrings.append(x)
        if class_names:
            for module_name, module in self.model.named_modules():
                if module_name and type(module).__name__ in class_names:
                    prefixes.append(f"{module_name}.")
        return prefixes, substrings

    def _setup_train(self, world_size):
        """Build dataloaders and optimizer on correct rank process."""
        td = self.td

        # Model
        with td.span("setup.model", sync_cuda=True):
            self.run_callbacks("on_pretrain_routine_start")
            ckpt = self.setup_model()
            self.model = self.model.to(self.device)
            self.set_model_attributes()

        # Freeze layers
        with td.span("setup.freeze_layers", sync_cuda=False):
            freeze_prefixes, freeze_substrings = self._resolve_freeze_names()
            self.freeze_layer_names = freeze_prefixes + freeze_substrings
            for k, v in self.model.named_parameters():
                # v.register_hook(lambda x: torch.nan_to_num(x))  # NaN to 0 (commented for erratic training results)
                if any(k.startswith(p) for p in freeze_prefixes) or any(s in k for s in freeze_substrings):
                    LOGGER.info(f"Freezing layer '{k}'")
                    v.requires_grad = False
                elif not v.requires_grad and v.dtype.is_floating_point:  # only floating point Tensor can require gradients
                    LOGGER.warning(
                        f"setting 'requires_grad=True' for frozen layer '{k}'. "
                        "See ultralytics.engine.trainer for customization of frozen layers."
                    )
                    v.requires_grad = True

        # Check AMP
        with td.span("setup.amp_ddp", sync_cuda=True):
            self.amp = torch.tensor(self.args.amp).to(self.device)  # True or False
            if self.amp and RANK in {-1, 0}:  # Single-GPU and DDP
                callbacks_backup = callbacks.default_callbacks.copy()  # backup callbacks as check_amp() resets them
                self.amp = torch.tensor(check_amp(self.model), device=self.device)
                callbacks.default_callbacks = callbacks_backup  # restore callbacks
            if RANK > -1 and world_size > 1:  # DDP
                dist.broadcast(self.amp.int(), src=0)  # broadcast from rank 0 to all other ranks; gloo errors with boolean
            self.amp = bool(self.amp)  # as boolean
            self.scaler = (
                torch.amp.GradScaler("cuda", enabled=self.amp) if TORCH_2_4 else torch.cuda.amp.GradScaler(enabled=self.amp)
            )
            if world_size > 1:
                self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[RANK], find_unused_parameters=self._resolve_find_unused_parameters())

        # Check imgsz
        with td.span("setup.check_imgsz_batch", sync_cuda=False):
            gs = max(int(self.model.stride.max() if hasattr(self.model, "stride") else 32), 32)  # grid size (max stride)
            self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
            self.stride = gs  # for multiscale training

            # Batch size
            if self.batch_size < 1 and RANK == -1:  # single-GPU only, estimate best batch size
                self.args.batch = self.batch_size = self.auto_batch()

        # Dataloaders
        with td.span("setup.dataloaders", sync_cuda=False):
            batch_size = self.batch_size // max(world_size, 1)
            self.train_loader = self.get_dataloader(
                self.data["train"], batch_size=batch_size, rank=LOCAL_RANK, mode="train"
            )
            if RANK in {-1, 0}:
                # Note: When training DOTA dataset, double batch size could get OOM on images with >2000 objects.
                self.test_loader = self.get_dataloader(
                    self.data.get("val") or self.data.get("test"),
                    batch_size=batch_size if self.args.task == "obb" else batch_size * 2,
                    rank=-1,
                    mode="val",
                )
                self.validator = self.get_validator()
                metric_keys = self.validator.metrics.keys + self.label_loss_items(prefix="val")
                self.metrics = dict(zip(metric_keys, [0] * len(metric_keys)))
                self.ema = ModelEMA(self.model)
                if self.args.plots:
                    self.plot_training_labels()

        # Optimizer
        with td.span("setup.optimizer_scheduler", sync_cuda=False):
            self.accumulate = max(round(self.args.nbs / self.batch_size), 1)  # accumulate loss before optimizing
            weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs  # scale weight_decay
            iterations = math.ceil(len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs)) * self.epochs
            self.optimizer = self.build_optimizer(
                model=self.model,
                name=self.args.optimizer,
                lr=self.args.lr0,
                momentum=self.args.momentum,
                decay=weight_decay,
                iterations=iterations,
            )
            # Scheduler
            self._setup_scheduler()
            self.stopper, self.stop = EarlyStopping(patience=self.args.patience), False

        with td.span("setup.resume_training", sync_cuda=False):
            self.resume_training(ckpt)
            self.scheduler.last_epoch = self.start_epoch - 1  # do not move

        with td.span("setup.callbacks", sync_cuda=False):
            self.run_callbacks("on_pretrain_routine_end")

    def _do_train(self, world_size=1):
        """Train the model with the specified world size."""
        td = self.td
        epoch = self.start_epoch
        setup_complete = False
        self._train_setup_complete = False
        try:
            if world_size > 1:
                self._setup_ddp(world_size)
            self._setup_train(world_size)
            setup_complete = True
            self._train_setup_complete = True

            nb = len(self.train_loader)  # number of batches
            nw = max(round(self.args.warmup_epochs * nb), 100) if self.args.warmup_epochs > 0 else -1  # warmup iterations
            last_opt_step = -1
            self.epoch_time = None
            self.epoch_time_start = time.time()
            self.train_time_start = time.time()
            self.run_callbacks("on_train_start")
            LOGGER.info(
                f"Image sizes {self.args.imgsz} train, {self.args.imgsz} val\n"
                f"Using {self.train_loader.num_workers * (world_size or 1)} dataloader workers\n"
                f"Logging results to {colorstr('bold', self.save_dir)}\n"
                f"Starting training for " + (f"{self.args.time} hours..." if self.args.time else f"{self.epochs} epochs...")
            )
            if self.args.close_mosaic:
                base_idx = (self.epochs - self.args.close_mosaic) * nb
                self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])
            epoch = self.start_epoch
            self.optimizer.zero_grad()  # zero any resumed gradients to ensure stability on train start
            while True:
                self.epoch = epoch
                td.begin_epoch(epoch)
                t_epoch = td.now(sync_cuda=False)

                with td.span("epoch.begin", sync_cuda=False, epoch=epoch):
                    self.run_callbacks("on_train_epoch_start")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")  # suppress 'Detected lr_scheduler.step() before optimizer.step()'
                        self.scheduler.step()

                self._model_train()
                if RANK != -1:
                    self.train_loader.sampler.set_epoch(epoch)

                # Update dataloader attributes (optional) -- kept before iter creation
                if epoch == (self.epochs - self.args.close_mosaic):
                    self._close_dataloader_mosaic()
                    self.train_loader.reset()

                if RANK in {-1, 0}:
                    LOGGER.info(self.progress_string())

                train_iter = iter(self.train_loader)
                pbar = TQDM(range(nb), total=nb) if RANK in {-1, 0} else range(nb)
                self.tloss = None

                for i in pbar:
                    t_wait = time.perf_counter()
                    batch = next(train_iter)
                    worker_meta = batch.get("_timedebug_worker_meta", {})
                    ready_abs = worker_meta.get("ready_abs")
                    if ready_abs is not None:
                        td.add_epoch_metric("batch.worker_ready_to_main", time.perf_counter() - ready_abs)
                    td.add_epoch_metric("batch.data_wait", time.perf_counter() - t_wait)
                    batch = self._consume_timedebug_worker_metrics(batch)

                    hook_start = td.now(sync_cuda=False)
                    self.run_callbacks("on_train_batch_start")
                    td.add_epoch_metric("batch.hook_start", td.now(sync_cuda=False) - hook_start)

                    ni = i + nb * epoch
                    if ni <= nw:
                        xi = [0, nw]  # x interp
                        self.accumulate = max(1, int(np.interp(ni, xi, [1, self.args.nbs / self.batch_size]).round()))
                        for j, x in enumerate(self.optimizer.param_groups):
                            x["lr"] = np.interp(
                                ni, xi, [self.args.warmup_bias_lr if j == 0 else 0.0, x["initial_lr"] * self.lf(epoch)]
                            )
                            if "momentum" in x:
                                x["momentum"] = np.interp(ni, xi, [self.args.warmup_momentum, self.args.momentum])

                    with td.span("batch.preprocess", sync_cuda=True, epoch=epoch, batch=i):
                        batch = self.preprocess_batch(batch)

                    with autocast(self.amp):
                        with td.span("batch.forward", sync_cuda=True, epoch=epoch, batch=i):
                            loss, self.loss_items = self.compute_batch_loss(batch)
                            self.loss = loss.sum()
                            if RANK != -1:
                                self.loss *= world_size
                            self.tloss = (
                                (self.tloss * i + self.loss_items) / (i + 1) if self.tloss is not None else self.loss_items
                            )

                    with td.span("batch.backward", sync_cuda=True, epoch=epoch, batch=i):
                        self.scaler.scale(self.loss).backward()

                    if ni - last_opt_step >= self.accumulate:
                        with td.span("batch.optimizer", sync_cuda=True, epoch=epoch, batch=i):
                            self.optimizer_step()
                        last_opt_step = ni

                        # Timed stopping
                        if self.args.time:
                            self.stop = (time.time() - self.train_time_start) > (self.args.time * 3600)
                            if RANK != -1:  # if DDP training
                                broadcast_list = [self.stop if RANK == 0 else None]
                                dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
                                self.stop = broadcast_list[0]
                            if self.stop:  # training time exceeded
                                break

                    hook_end = td.now(sync_cuda=False)
                    if RANK in {-1, 0}:
                        # Update tqdm description
                        loss_length = self.tloss.shape[0] if len(self.tloss.shape) else 1
                        pbar.set_description(
                            ("%11s" * 2 + "%11.4g" * (2 + loss_length))
                            % (
                                f"{epoch + 1}/{self.epochs}",
                                f"{self._get_memory():.3g}G",  # (GB) GPU memory util
                                *(self.tloss if loss_length > 1 else torch.unsqueeze(self.tloss, 0)),  # losses
                                batch["cls"].shape[0],  # batch size, i.e. 8
                                batch["img"].shape[-1],  # imgsz, i.e 640
                            )
                        )
                        self.run_callbacks("on_batch_end")
                        if self.args.plots and ni in self.plot_idx:
                            self.plot_training_samples(batch, ni)
                    self.run_callbacks("on_train_batch_end")
                    td.add_epoch_metric("batch.hook_end", td.now(sync_cuda=False) - hook_end)

                with td.span("epoch.end", sync_cuda=False, epoch=epoch):
                    self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}
                    self.run_callbacks("on_train_epoch_end")
                    self._update_progressive_criterion()

                final_epoch = epoch + 1 >= self.epochs
                should_validate = RANK in {-1, 0} and (
                    self.args.val or final_epoch or self.stopper.possible_stop or self.stop
                )
                if should_validate:
                    self._clear_memory(threshold=0.5)
                    self._measure_validation(epoch)

                save_elapsed = 0.0
                if RANK in {-1, 0}:
                    self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                    self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
                    if self.args.time:
                        self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)
                    if self.args.save or final_epoch:
                        t_save = td.now(sync_cuda=True)
                        self.save_model()
                        save_elapsed = td.now(sync_cuda=True) - t_save
                        td.add_epoch_metric("epoch.save.total", save_elapsed)
                        self.run_callbacks("on_model_save")

                epoch_total = td.now(sync_cuda=True) - t_epoch
                self.epoch_time = time.time() - self.epoch_time_start
                self.epoch_time_start = time.time()
                td.end_epoch(total=epoch_total, final_epoch=final_epoch, saved=save_elapsed > 0.0)

                if self.args.time:
                    mean_epoch_time = (time.time() - self.train_time_start) / (epoch - self.start_epoch + 1)
                    self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                    self._setup_scheduler()
                    self.scheduler.last_epoch = self.epoch  # do not move
                    self.stop |= epoch >= self.epochs  # stop if exceeded epochs
                self.run_callbacks("on_fit_epoch_end")
                self._clear_memory(0.5)  # clear if memory utilization > 50%

                # Early Stopping
                if RANK != -1:  # if DDP training
                    broadcast_list = [self.stop if RANK == 0 else None]
                    dist.broadcast_object_list(broadcast_list, 0)  # broadcast 'stop' to all ranks
                    self.stop = broadcast_list[0]
                if self.stop:
                    break  # must break all DDP ranks
                epoch += 1
        finally:
            try:
                if RANK in {-1, 0}:
                    if setup_complete and getattr(self, "_checkpoint_written", False):
                        with td.span("final.final_eval", sync_cuda=True):
                            self.final_eval()
                            if self.args.plots:
                                self.plot_metrics()
                    if self.train_time_start is not None:
                        seconds = time.time() - self.train_time_start
                        LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs completed in {seconds / 3600:.3f} hours.")
                    if setup_complete:
                        with td.span("final.on_train_end", sync_cuda=False):
                            self.run_callbacks("on_train_end")
                with td.span("final.teardown", sync_cuda=False):
                    self._clear_memory()
                    unset_deterministic()
                    self.run_callbacks("teardown")
            finally:
                td.close()

    def _consume_timedebug_worker_metrics(self, batch: dict[str, Any]) -> dict[str, Any]:
        """提取 worker 私有 timing 元数据，并在当前 epoch 上聚合。stats/meta 分离消费。"""
        batch_stats = batch.pop("_timedebug_worker_stats", None)
        batch.pop("_timedebug_worker_meta", None)
        batch.pop("_timedebug_enabled", None)
        if batch_stats:
            for key, stat in batch_stats.items():
                self.td.add_epoch_aggregate(f"worker.{key}", stat)
        return batch

    def _measure_validation(self, epoch: int) -> float:
        """运行 validation，并把 validator 内部速度拆分写入 timedebug.log。"""
        # update EMA attributes before validation (moved from caller)
        self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])
        t0 = self.td.now(sync_cuda=True)
        self.metrics, self.fitness = self.validate()
        elapsed = self.td.now(sync_cuda=True) - t0
        self.td.add_epoch_metric("epoch.val.total", elapsed)
        self.td.log_event(
            "validation_speed",
            epoch=epoch,
            preprocess_ms=self.validator.speed["preprocess"],
            inference_ms=self.validator.speed["inference"],
            loss_ms=self.validator.speed["loss"],
            postprocess_ms=self.validator.speed["postprocess"],
        )
        return elapsed

    def _update_progressive_criterion(self):
        """Update ProgLoss weights if using E2ELoss (YOLO26 loss26=true with loss_prog=true)."""
        model_unwrapped = self.model.module if hasattr(self.model, 'module') else self.model
        criterion = getattr(model_unwrapped, 'criterion', None)
        if criterion is not None and hasattr(criterion, 'update'):
            criterion.update()  # Update o2m/o2o weights for progressive loss decay

    def auto_batch(self, max_num_obj=0):
        """Calculate optimal batch size based on model and device memory constraints."""
        return check_train_batch_size(
            model=self.model,
            imgsz=self.args.imgsz,
            amp=self.amp,
            batch=self.batch_size,
            max_num_obj=max_num_obj,
        )  # returns batch size

    def _get_memory(self, fraction=False):
        """Get accelerator memory utilization in GB or as a fraction of total memory."""
        memory, total = 0, 0
        if self.device.type == "mps":
            memory = torch.mps.driver_allocated_memory()
            if fraction:
                return __import__("psutil").virtual_memory().percent / 100
        elif self.device.type != "cpu":
            memory = torch.cuda.memory_reserved()
            if fraction:
                total = torch.cuda.get_device_properties(self.device).total_memory
        return ((memory / total) if total > 0 else 0) if fraction else (memory / 2**30)

    def _clear_memory(self, threshold: float = None):
        """Clear accelerator memory by calling garbage collector and emptying cache."""
        if threshold:
            assert 0 <= threshold <= 1, "Threshold must be between 0 and 1."
            if self._get_memory(fraction=True) <= threshold:
                return
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cpu":
            return
        else:
            torch.cuda.empty_cache()

    def read_results_csv(self):
        """Read results.csv into a dictionary using pandas."""
        import pandas as pd  # scope for faster 'import ultralytics'

        return pd.read_csv(self.csv).to_dict(orient="list")

    def _model_train(self):
        """Set model in training mode."""
        self.model.train()
        # Freeze BN stat
        for n, m in self.model.named_modules():
            if any(filter(lambda f: f in n, self.freeze_layer_names)) and isinstance(m, nn.BatchNorm2d):
                m.eval()

    def save_model(self):
        """Save model training checkpoints with additional metadata."""
        import io

        # Serialize ckpt to a byte buffer once (faster than repeated torch.save() calls)
        buffer = io.BytesIO()
        torch.save(
            {
                "epoch": self.epoch,
                "best_fitness": self.best_fitness,
                "model": None,  # resume and final checkpoints derive from EMA
                "ema": prepare_model_for_checkpoint(self.ema.ema, source_name="checkpoint EMA model"),
                "updates": self.ema.updates,
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "train_args": sanitize_checkpoint_train_args(vars(self.args)),  # save as dict
                "train_metrics": {**self.metrics, **{"fitness": self.fitness}},
                "train_results": self.read_results_csv(),
                "date": datetime.now().isoformat(),
                "version": __version__,
                "license": "AGPL-3.0 (https://ultralytics.com/license)",
                "docs": "https://docs.ultralytics.com",
            },
            buffer,
        )
        serialized_ckpt = buffer.getvalue()  # get the serialized content to save

        # Save checkpoints
        self.last.write_bytes(serialized_ckpt)  # save last.pt
        if self.best_fitness == self.fitness:
            self.best.write_bytes(serialized_ckpt)  # save best.pt
        if (self.save_period > 0) and (self.epoch % self.save_period == 0):
            (self.wdir / f"epoch{self.epoch}.pt").write_bytes(serialized_ckpt)  # save epoch, i.e. 'epoch3.pt'
        self._checkpoint_written = True
        # if self.args.close_mosaic and self.epoch == (self.epochs - self.args.close_mosaic - 1):
        #    (self.wdir / "last_mosaic.pt").write_bytes(serialized_ckpt)  # save mosaic checkpoint

    def get_dataset(self):
        """
        Get train and validation datasets from data dictionary.

        Returns:
            (dict): A dictionary containing the training/validation/test dataset and category names.
        """
        try:
            if self.args.task == "classify":
                data = check_cls_dataset(self.args.data)
            elif self.args.data.rsplit(".", 1)[-1] in {"yaml", "yml"} or self.args.task in {
                "detect",
                "segment",
                "pose",
                "obb",
            }:
                data = check_det_dataset(self.args.data)
                if "yaml_file" in data:
                    self.args.data = data["yaml_file"]  # for validating 'yolo train data=url.zip' usage
        except Exception as e:
            raise RuntimeError(emojis(f"Dataset '{clean_url(self.args.data)}' error ❌ {e}")) from e
        if self.args.single_cls:
            LOGGER.info("Overriding class names with single class.")
            data["names"] = {0: "item"}
            data["nc"] = 1
        return data

    def setup_model(self):
        """
        Load, create, or download model for any task.

        Returns:
            (dict): Optional checkpoint to resume training from.
        """
        if isinstance(self.model, torch.nn.Module):  # if model is loaded beforehand. No setup needed
            return

        cfg, weights = self.model, None
        ckpt = None
        if str(self.model).endswith(".pt"):
            weights, ckpt = attempt_load_one_weight(self.model)
            cfg = weights.yaml
        elif isinstance(self.args.pretrained, (str, Path)):
            weights, _ = attempt_load_one_weight(self.args.pretrained)

        # Apply explicit model compound scale selection (YAML `scales`) when requested.
        # Note: this only applies when building from YAML. It is not supported when training from a .pt checkpoint.
        model_scale = getattr(self.args, "model_scale", None)
        if model_scale:
            if str(self.model).endswith(".pt"):
                raise ValueError("model_scale/scale can only be used when building from YAML (not from a .pt checkpoint).")
            if not isinstance(cfg, dict):
                from ultralytics.nn.tasks import yaml_model_load

                cfg = yaml_model_load(cfg)
            cfg = deepcopy(cfg)
            scales = cfg.get("scales")
            if not scales:
                raise ValueError("model_scale/scale was set, but the model YAML does not define `scales:`.")
            if model_scale not in scales:
                raise ValueError(f"Invalid model_scale/scale='{model_scale}'. Valid keys are {list(scales)}.")
            cfg["scale"] = model_scale

        self.model = self.get_model(cfg=cfg, weights=weights, verbose=RANK == -1)  # calls Model(cfg, weights)
        return ckpt

    def optimizer_step(self):
        """Perform a single step of the training optimizer with gradient clipping and EMA update."""
        self.scaler.unscale_(self.optimizer)  # unscale gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)  # clip gradients
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def preprocess_batch(self, batch):
        """Allow custom preprocessing model inputs and ground truths depending on task type."""
        return batch

    def compute_batch_loss(self, batch):
        """Compute batch loss. Default implementation calls self.model(batch).

        Subclasses (e.g. distillation trainers) can override this method to inject
        additional loss terms without modifying the model's default forward/loss semantics.

        Args:
            batch: Preprocessed batch data.

        Returns:
            (torch.Tensor, torch.Tensor): Tuple of (loss, loss_items).
        """
        return self.model(batch)

    def validate(self):
        """
        Run validation on test set using self.validator.

        Returns:
            metrics (dict): Dictionary of validation metrics.
            fitness (float): Fitness score for the validation.
        """
        metrics = self.validator(self)
        fitness = metrics.pop("fitness", -self.loss.detach().cpu().numpy())  # use loss as fitness measure if not found
        if not self.best_fitness or self.best_fitness < fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Get model and raise NotImplementedError for loading cfg files."""
        raise NotImplementedError("This task trainer doesn't support loading cfg files")

    def get_validator(self):
        """Return a NotImplementedError when the get_validator function is called."""
        raise NotImplementedError("get_validator function not implemented in trainer")

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        """Return dataloader derived from torch.data.Dataloader."""
        raise NotImplementedError("get_dataloader function not implemented in trainer")

    def build_dataset(self, img_path, mode="train", batch=None):
        """Build dataset."""
        raise NotImplementedError("build_dataset function not implemented in trainer")

    def label_loss_items(self, loss_items=None, prefix="train"):
        """
        Return a loss dict with labelled training loss items tensor.

        Note:
            This is not needed for classification but necessary for segmentation & detection
        """
        return {"loss": loss_items} if loss_items is not None else ["loss"]

    def set_model_attributes(self):
        """Set or update model parameters before training."""
        self.model.names = self.data["names"]

    def build_targets(self, preds, targets):
        """Build target tensors for training YOLO model."""
        pass

    def progress_string(self):
        """Return a string describing training progress."""
        return ""

    # TODO: may need to put these following functions into callback
    def plot_training_samples(self, batch, ni):
        """Plot training samples during YOLO training."""
        pass

    def plot_training_labels(self):
        """Plot training labels for YOLO model."""
        pass

    def save_metrics(self, metrics):
        """Save training metrics to a CSV file."""
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 2  # number of cols
        s = "" if self.csv.exists() else (("%s," * n % tuple(["epoch", "time"] + keys)).rstrip(",") + "\n")  # header
        t = time.time() - self.train_time_start
        with open(self.csv, "a", encoding="utf-8") as f:
            f.write(s + ("%.6g," * n % tuple([self.epoch + 1, t] + vals)).rstrip(",") + "\n")

    def plot_metrics(self):
        """Plot and display metrics visually."""
        pass

    def on_plot(self, name, data=None):
        """Register plots (e.g. to be consumed in callbacks)."""
        path = Path(name)
        self.plots[path] = {"data": data, "timestamp": time.time()}

    def final_eval(self):
        """Perform final evaluation and validation for object detection YOLO model."""
        if not getattr(self, "_checkpoint_written", False):
            return
        ckpt = {}
        for f in self.last, self.best:
            if f.exists():
                if f is self.last:
                    ckpt = strip_optimizer(f)
                elif f is self.best:
                    k = "train_results"  # update best.pt train_metrics from last.pt
                    strip_optimizer(f, updates={k: ckpt[k]} if k in ckpt else None)
                    if getattr(self, "validator", None) is None:
                        continue
                    LOGGER.info(f"\nValidating {f}...")
                    self.validator.args.plots = self.args.plots
                    self.metrics = self.validator(model=f)
                    self.metrics.pop("fitness", None)
                    self.run_callbacks("on_fit_epoch_end")

    def check_resume(self, overrides):
        """Check if resume checkpoint exists and update arguments accordingly."""
        resume = self.args.resume
        if resume:
            ms = getattr(self.args, "model_scale", None)
            s = getattr(self.args, "scale", None)
            if ms is not None or (isinstance(s, str) and s.strip().lower() in MODEL_SCALE_ALIASES):
                raise ValueError("model_scale/scale is not supported with resume=True. Resume uses checkpoint architecture.")
            try:
                exists = isinstance(resume, (str, Path)) and Path(resume).exists()
                last = Path(check_file(resume) if exists else get_latest_run())

                # Check that resume data YAML exists, otherwise strip to force re-download of dataset
                ckpt_args = attempt_load_weights(last).args
                if not isinstance(ckpt_args["data"], dict) and not Path(ckpt_args["data"]).exists():
                    ckpt_args["data"] = self.args.data

                resume = True
                self.args = get_cfg(ckpt_args)
                self.args.model = self.args.resume = str(last)  # reinstate model
                for k in (
                    "imgsz",
                    "batch",
                    "device",
                    "close_mosaic",
                ):  # allow arg updates to reduce memory or update device on resume
                    if k in overrides:
                        setattr(self.args, k, overrides[k])

            except Exception as e:
                raise FileNotFoundError(
                    "Resume checkpoint not found. Please pass a valid checkpoint to resume from, "
                    "i.e. 'yolo train resume model=path/to/last.pt'"
                ) from e
        self.resume = resume

    def resume_training(self, ckpt):
        """Resume YOLO training from given epoch and best fitness."""
        if ckpt is None or not self.resume:
            return
        best_fitness = 0.0
        start_epoch = ckpt.get("epoch", -1) + 1
        if ckpt.get("optimizer", None) is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])  # optimizer
            best_fitness = ckpt["best_fitness"]
        if self.ema and ckpt.get("ema"):
            self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())  # EMA
            self.ema.updates = ckpt["updates"]
        assert start_epoch > 0, (
            f"{self.args.model} training to {self.epochs} epochs is finished, nothing to resume.\n"
            f"Start a new training without resuming, i.e. 'yolo train model={self.args.model}'"
        )
        LOGGER.info(f"Resuming training {self.args.model} from epoch {start_epoch + 1} to {self.epochs} total epochs")
        if self.epochs < start_epoch:
            LOGGER.info(
                f"{self.model} has been trained for {ckpt['epoch']} epochs. Fine-tuning for {self.epochs} more epochs."
            )
            self.epochs += ckpt["epoch"]  # finetune additional epochs
        self.best_fitness = best_fitness
        self.start_epoch = start_epoch
        if start_epoch > (self.epochs - self.args.close_mosaic):
            self._close_dataloader_mosaic()

    def _close_dataloader_mosaic(self):
        """Update dataloaders to stop using mosaic augmentation."""
        if hasattr(self.train_loader.dataset, "mosaic"):
            self.train_loader.dataset.mosaic = False
        if hasattr(self.train_loader.dataset, "close_mosaic"):
            LOGGER.info("Closing dataloader mosaic")
            self.train_loader.dataset.close_mosaic(hyp=copy(self.args))

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """
        Construct an optimizer for the given model.

        Args:
            model (torch.nn.Module): The model for which to build an optimizer.
            name (str, optional): The name of the optimizer to use. If 'auto', the optimizer is selected
                based on the number of iterations. Supports: Adam, Adamax, AdamW, NAdam, RAdam, RMSProp, SGD, MuSGD.
            lr (float, optional): The learning rate for the optimizer.
            momentum (float, optional): The momentum factor for the optimizer.
            decay (float, optional): The weight decay for the optimizer.
            iterations (float, optional): The number of iterations, which determines the optimizer if
                name is 'auto'.

        Returns:
            (torch.optim.Optimizer): The constructed optimizer.

        Notes:
            - MuSGD is a hybrid optimizer combining Muon and SGD, inspired by Moonshot AI's Kimi K2.
            - MuSGD applies orthogonalization updates to 2D+ parameters (conv weights, linear layers).
            - When using MuSGD, a 4th parameter group is created for Muon-enabled parameters.
        """
        # Determine if MuSGD is requested
        use_muon = name.lower() == "musgd" if isinstance(name, str) else False

        # Use dict-based parameter groups for MuSGD, list-based for others
        if use_muon:
            g = [{}, {}, {}, {}]  # 4 parameter groups: weight(decay), weight(no decay), bias, muon
        else:
            g = [], [], []  # 3 parameter groups: weight(decay), weight(no decay), bias

        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers

        if name == "auto":
            LOGGER.info(
                f"{colorstr('optimizer:')} 'optimizer=auto' found, "
                f"ignoring 'lr0={self.args.lr0}' and 'momentum={self.args.momentum}' and "
                f"determining best 'optimizer', 'lr0' and 'momentum' automatically... "
            )
            nc = self.data.get("nc", 10)  # number of classes
            lr_fit = round(0.002 * 5 / (4 + nc), 6)  # lr0 fit equation to 6 decimal places
            # Keep SGD as default for backward compatibility
            name, lr, momentum = ("SGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
            self.args.warmup_bias_lr = 0.0  # no higher than 0.01 for Adam

        # Classify parameters into groups
        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                if use_muon and param.ndim >= 2:
                    # For MuSGD: 2D+ parameters use Muon+SGD hybrid
                    g[3][fullname] = param
                elif "bias" in fullname:  # bias (no decay)
                    if use_muon:
                        g[2][fullname] = param
                    else:
                        g[2].append(param)
                elif isinstance(module, bn) or "logit_scale" in fullname:  # weight (no decay)
                    if use_muon:
                        g[1][fullname] = param
                    else:
                        g[1].append(param)
                else:  # weight (with decay)
                    if use_muon:
                        g[0][fullname] = param
                    else:
                        g[0].append(param)

        # Build optimizer based on name
        optimizers = {"Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp", "SGD", "MuSGD", "auto"}
        name = {x.lower(): x for x in optimizers}.get(name.lower())

        if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
            optimizer = getattr(optim, name, optim.Adam)(g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
            optimizer.add_param_group({"params": g[0], "weight_decay": decay})
            optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
            LOGGER.info(
                f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
                f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0)"
            )
        elif name == "RMSProp":
            optimizer = optim.RMSprop(g[2], lr=lr, momentum=momentum)
            optimizer.add_param_group({"params": g[0], "weight_decay": decay})
            optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
            LOGGER.info(
                f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
                f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0)"
            )
        elif name == "SGD":
            optimizer = optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
            optimizer.add_param_group({"params": g[0], "weight_decay": decay})
            optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
            LOGGER.info(
                f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
                f"{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0)"
            )
        elif name == "MuSGD":
            # Build MuSGD optimizer with 4 parameter groups
            import re

            optim_args = dict(lr=lr, momentum=momentum, nesterov=True)

            # Convert dict-based groups to param lists
            g[0] = {"params": list(g[0].values()), **optim_args, "weight_decay": decay, "use_muon": False}
            g[1] = {"params": list(g[1].values()), **optim_args, "weight_decay": 0.0, "use_muon": False}
            g[2] = {"params": list(g[2].values()), **optim_args, "weight_decay": 0.0, "use_muon": False}
            g[3] = {"params": list(g[3].values()), **optim_args, "weight_decay": decay, "use_muon": True}

            # Optional: higher lr for certain parameters (head layers)
            pattern = re.compile(r"(?=.*23)(?=.*cv3)|proto\.semseg|flow_model")
            g_ = []  # new param groups with adjusted lr
            for group_idx, x in enumerate(g):
                if not x["params"]:
                    continue
                # For MuSGD param group, apply lr scaling to head layers
                if group_idx == 3:
                    # Separate params needing higher lr
                    p_high_lr = []
                    p_normal_lr = []
                    for param in x["params"]:
                        # Check if param name matches pattern (need to track names)
                        p_normal_lr.append(param)
                    if p_normal_lr:
                        g_.append({**x, "params": p_normal_lr})
                else:
                    g_.append(x)

            optimizer = MuSGD(params=g_)
            muon_count = len(g[3]["params"]) if g[3]["params"] else 0
            LOGGER.info(
                f"{colorstr('optimizer:')} MuSGD(lr={lr}, momentum={momentum}) with parameter groups "
                f"{len(g[1]['params'])} weight(decay=0.0), {len(g[0]['params'])} weight(decay={decay}), "
                f"{len(g[2]['params'])} bias(decay=0.0), {muon_count} muon(decay={decay})"
            )
        else:
            raise NotImplementedError(
                f"Optimizer '{name}' not found in list of available optimizers {optimizers}. "
                "Request support for addition optimizers at https://github.com/ultralytics/ultralytics."
            )

        return optimizer
