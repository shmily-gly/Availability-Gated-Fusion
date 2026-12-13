from copy import copy, deepcopy
from typing import Optional

import math
import random
import torch.nn as nn

from ultralytics.models.yolo.segment.train import SegmentationTrainer
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.multimodal.precision_contract import (


    apply_dataset_precision_contract,
    extract_batch_precision_contract,
)
from ultralytics.utils import LOGGER, DEFAULT_CFG, RANK
from ultralytics.utils.torch_utils import de_parallel
from ultralytics.nn.mm.complexity import compute_default_multimodal_complexity_report, log_default_complexity
from ultralytics.utils.torch_utils import torch_distributed_zero_first
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.nn.mm.utils import (
    extract_x_modality_name_from_data,
    get_modality_path_from_data,
    normalize_modality_token,
    resolve_rgb_x_pair,
    set_single_modal_build_metadata_in_ckpt,
    set_x_modality_name_in_ckpt_metadata,
    sync_x_modality_name_to_model,
)
from ultralytics.engine.afss import AFSSConfig, AFSSRuntime

def _val_mm_contract(data):
    """val/predict 侧取契约：按 data 配置键控缓存（跨数据集不会串味）。"""
    from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract_cached
    return resolve_multimodal_channel_contract_cached(data=data)



class MultiModalSegmentationTrainer(SegmentationTrainer):
    """
    Multimodal segmentation trainer for RGB+X inputs.

    This mirrors the YOLOMM detection trainer while switching the task to
    segmentation and using SegmentationModel for the head.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        if overrides is None:
            overrides = {}
        overrides["task"] = "segment"
        super().__init__(cfg, overrides, _callbacks)

        self.modality = normalize_modality_token(getattr(self.args, "modality", None))
        # 回写 args，确保训练内 validator/copy(args) 看到一致 token
        self.args.modality = self.modality
        self.is_dual_modal = self.modality is None
        self.is_modality_ablation = self.modality is not None
        self.is_single_modal = self.is_modality_ablation

        self._sync_afss_task_name()
        self.afss_config = AFSSConfig.from_args(self.args)
        self.afss_runtime = None
        if self.afss_config.enabled:
            self.add_callback("on_train_start", self._afss_on_train_start)
            self.add_callback("on_train_epoch_start", self._afss_on_train_epoch_start)
            self.add_callback("on_train_epoch_end", self._afss_on_train_epoch_end)
            LOGGER.info(
                "AFSS 配置已启用: task=%s warmup=%d, update_interval=%d, score_conf=%.3f, score_iou=%.3f, "
                "ema_alpha=%.3f, state_dir=%s",
                self.afss_config.task_name,
                self.afss_config.warmup_epochs,
                self.afss_config.state_update_interval,
                self.afss_config.score_conf,
                self.afss_config.score_iou,
                self.afss_config.state_ema_alpha,
                self.afss_config.state_dir,
            )

    # -----------------
    # Dataset building
    # -----------------
    def build_dataset(self, img_path, mode: str = "train", batch: Optional[int] = None):
        # Resolve x-modality info from data config
        x_modality, x_dir = self._resolve_x_modality_and_dir()

        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)

        return build_yolo_dataset(
            self.args,
            img_path,
            batch,
            self.data,
            mode=mode,
            rect=mode == "val",
            stride=gs,
            multi_modal_image=True,
            x_modality=x_modality,
            x_modality_dir=x_dir,
            enable_self_modal_generation=getattr(self.args, "enable_self_modal_generation", False),
            precision_report_dir=self.save_dir,
        )

    # -----------
    # Model init
    # -----------
    def get_model(self, cfg: str | dict | None = None, weights: str | None = None, verbose: bool = True):
        # 契约驱动：通道数只来自 resolve_multimodal_channel_contract（决策 §1）
        from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract
        contract = resolve_multimodal_channel_contract(data=self.data, model_cfg=cfg if isinstance(cfg, (str, dict)) else None)
        self._mm_contract = contract
        channels = contract.fused_ch
        if verbose and RANK in {-1, 0}:
            tag = "消融" if self.modality else "多模态"
            modal_info = " + ".join(
                f"{name}({slot},{ch}ch)"
                for slot, name, ch in zip(contract.slots, contract.modality_names, contract.modality_channels)
            )
            LOGGER.info(f"{tag}分割模型初始化: {modal_info} = {channels}ch")

        # 构建多模态 cfg_dict（build-time single_modal注入 + dataset_config注入）
        from ultralytics.nn.mm.utils import prepare_multimodal_build_cfg

        cfg_dict = prepare_multimodal_build_cfg(cfg, self.data, self.args, LOGGER, contract=contract)
        model = SegmentationModel(cfg_dict, nc=self.data["nc"], ch=channels, verbose=verbose and RANK == -1)

        if hasattr(model, "multimodal_router") and model.multimodal_router:
            model.multimodal_router.assert_contract_matches(contract)
            model.multimodal_router.update_dataset_config(self.data, update_x_channels=False)

        if hasattr(model, "mm_router") and model.mm_router and self.modality:
            model.mm_router.set_runtime_params(
                self.modality,
                strategy=getattr(self.args, "ablation_strategy", None),
                seed=getattr(self.args, "seed", None),
            )

        if weights:
            model.load(weights)

        sync_x_modality_name_to_model(model, extract_x_modality_name_from_data(getattr(self, "data", None)))

        # Unified multimodal complexity logs
        try:
            imgsz = int(getattr(self.args, "imgsz", 640))
            report = compute_default_multimodal_complexity_report(model, imgsz=imgsz)
            log_default_complexity(model, report, LOGGER)
        except Exception as e:
            LOGGER.warning(f"模型复杂度统计失败（可忽略，不影响训练）：{e}")

        # Configure Segment26 semseg auxiliary head if present
        head = model.model[-1]
        if hasattr(head, "set_semseg_aux_enabled"):
            head.set_semseg_aux_enabled(float(getattr(self.args, "aux_semseg_gain", 0.1)) != 0.0)

        return model

    def get_validator(self):
        from ultralytics.models.yolo.multimodal.segment.val import MultiModalSegmentationValidator

        # Visible loss items: box, seg, cls, dfl (semseg only internal)
        self.loss_names = "box_loss", "seg_loss", "cls_loss", "dfl_loss"
        return MultiModalSegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def _sync_afss_task_name(self):
        """Keep AFSS task wiring aligned with trainer task for adapter-based runtime."""
        setattr(self.args, "afss_task_name", str(getattr(self.args, "task", "segment")))

    def _ensure_afss_runtime(self, dataset):
        """Initialize AFSS runtime once training dataset is available."""
        if not self.afss_config.enabled or self.afss_runtime is not None:
            return self.afss_runtime
        self._sync_afss_task_name()
        self.afss_config = AFSSConfig.from_args(self.args)
        self.afss_runtime = AFSSRuntime.from_dataset(
            dataset=dataset,
            args=self.args,
            save_dir=self.save_dir,
            resume=bool(getattr(self.args, "resume", False)),
        )
        return self.afss_runtime

    def _afss_on_train_start(self, trainer):
        """Callback: announce AFSS bootstrap runtime."""
        if trainer.afss_runtime is not None:
            trainer.afss_runtime.on_train_start()

    def _afss_on_train_epoch_start(self, trainer):
        """Callback: refresh AFSS epoch selection."""
        if trainer.afss_runtime is not None:
            trainer.afss_runtime.on_train_epoch_start(trainer.epoch)

    def _afss_on_train_epoch_end(self, trainer):
        """Callback: persist AFSS state snapshot and run scheduled scoring."""
        if trainer.afss_runtime is not None:
            trainer.afss_runtime.on_train_epoch_end(
                trainer.epoch,
                trainer=trainer,
                validator=trainer.validator,
            )

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        """Construct dataloader with optional AFSS sampler injection for training."""
        assert mode in {"train", "val"}, f"Mode must be 'train' or 'val', not {mode}."
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle:
            LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False
        workers = self.args.workers if mode == "train" else self.args.workers * 2
        sampler_override = None
        if mode == "train" and self.afss_config.enabled:
            runtime = self._ensure_afss_runtime(dataset)
            sampler_override = runtime.create_sampler(rank=rank, shuffle=shuffle)
        return build_dataloader(
            dataset,
            batch_size,
            workers,
            shuffle,
            rank,
            sampler_override=sampler_override,
        )

    # -----------------
    # Batch preprocessing
    # -----------------
    def preprocess_batch(self, batch):
        """多模态分割感知的预处理。

        与 MultiModalDetectionTrainer.preprocess_batch 保持一致的 contract 归一化策略，
        并保留分割任务所需的 masks 处理。
        """
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        raw_dtype = batch["img"].dtype
        img = batch["img"].float()

        # contract-driven preprocessing
        img = apply_dataset_precision_contract(img, extract_batch_precision_contract(batch), raw_dtype=raw_dtype)
        batch["img"] = img

        # masks 处理（分割任务特有）
        if "masks" in batch:
            batch["masks"] = batch["masks"].to(self.device).float()

        if self.args.multi_scale:
            imgs = batch["img"]
            sz = (
                random.randrange(int(self.args.imgsz * 0.5), int(self.args.imgsz * 1.5 + self.stride))
                // self.stride
                * self.stride
            )
            sf = sz / max(imgs.shape[2:])
            if sf != 1:
                ns = [math.ceil(x * sf / self.stride) * self.stride for x in imgs.shape[2:]]
                imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs

        return batch

    # -----------------
    # Helper utilities
    # -----------------
    def _resolve_x_modality_and_dir(self) -> tuple[str, Optional[str]]:
        data = getattr(self, "data", {}) or {}
        _rgb_modality, x_mod = resolve_rgb_x_pair(data, default_x=extract_x_modality_name_from_data(data) or "depth")
        if x_mod == "unknown":
            LOGGER.warning("无法自动确定X模态类型，使用默认值: depth")
            x_mod = "depth"
        return x_mod, get_modality_path_from_data(data, x_mod)

    # -----------------
    # Visualization
    # -----------------
    def plot_training_samples(self, batch, ni):
        """
        绘制多模态训练样本 — 改为薄包装，全部委托 MultiModalPlotter。

        支持：
        - 多模态训练（未传 modality）：输出 RGB、X 与并排对比图
        - 模态消融（传入 modality）：rgb 仅输出 RGB；X 仅输出对应 X 模态
        - 分割任务：传 masks（实例分割掩码 [N, H, W]）
        """
        from ultralytics.models.utils.multimodal.plotter import MultiModalPlotter
        from ultralytics.models.utils.multimodal.vis import (
            extract_precision_contract_from_batch,
            ensure_batch_idx_long,
        )

        xch = _val_mm_contract(self.data).secondary_ch  # deprecated; fused = _val_mm_contract(self.data).fused_ch

        plotter = MultiModalPlotter(self.save_dir, on_plot=self.on_plot)
        plotter.plot_batch(
            stage="train", source="labels", images=batch["img"],
            batch_idx=ensure_batch_idx_long(batch["batch_idx"]),
            cls=batch["cls"].squeeze(-1), bboxes=batch["bboxes"],
            contract=_val_mm_contract(getattr(self, 'data', None)),
            data=getattr(self, 'data', None),
            precision_contract=extract_precision_contract_from_batch(batch),
            masks=batch.get("masks"),
            paths=batch["im_file"], batch_ni=ni,
            threaded=True,  # 异步绘图，恢复旧版 @threaded 行为
        )

    # -----------------
    # Checkpoint I/O
    # -----------------
    def save_model(self):
        """保存模型并写入多模态元信息（与检测版一致）。"""
        from ultralytics.utils.patches import torch_load
        import torch

        super().save_model()

        x_modality_name = extract_x_modality_name_from_data(getattr(self, "data", None))
        ckpt = torch_load(self.last, map_location='cpu')
        set_x_modality_name_in_ckpt_metadata(ckpt, x_modality_name)
        from ultralytics.nn.mm.utils import set_mm_contract_in_ckpt
        set_mm_contract_in_ckpt(ckpt, getattr(self, '_mm_contract', None))
        set_single_modal_build_metadata_in_ckpt(ckpt, model=self.model, args=self.args)
        if hasattr(self, 'multimodal_config'):
            ckpt['multimodal_config'] = getattr(self, 'multimodal_config', None)
        ckpt['modality'] = self.modality
        torch.save(ckpt, self.last)

        if self.best.exists():
            ckpt_best = torch_load(self.best, map_location='cpu')
            set_x_modality_name_in_ckpt_metadata(ckpt_best, x_modality_name)
            set_single_modal_build_metadata_in_ckpt(ckpt_best, model=self.model, args=self.args)
            if hasattr(self, 'multimodal_config'):
                ckpt_best['multimodal_config'] = getattr(self, 'multimodal_config', None)
            ckpt_best['modality'] = self.modality
            torch.save(ckpt_best, self.best)

    def final_eval(self):
        """最终评估后记录多模态信息。"""
        super().final_eval()

        # 导出 LLM 友好的 JSON 格式验证结果
        from ultralytics.utils.llm_export import export_final_val_llm_json

        try:
            export_final_val_llm_json(self)
        except Exception as e:
            LOGGER.warning(f"LLM JSON export failed: {e}")

        if hasattr(self, 'multimodal_config') and self.multimodal_config:
            _rgb_modality, x_modality = resolve_rgb_x_pair(self.multimodal_config['models'], strict=True)
            if self.modality:
                LOGGER.info(f"最终评估完成 - 模态消融: {self.modality}-only")
            else:
                LOGGER.info(f"最终评估完成 - 双模态训练: RGB+{x_modality}")
        else:
            LOGGER.info("最终评估完成 - 多模态分割")
