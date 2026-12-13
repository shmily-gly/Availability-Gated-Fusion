# Ultralytics YOLO 🚀, AGPL-3.0 license

import math
import random

import torch
import torch.nn as nn
from copy import copy

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.data.build import build_yolo_dataset, build_dataloader
from ultralytics.data.mm_subset import curriculum_probs
from ultralytics.data.multimodal.precision_contract import (


    apply_dataset_precision_contract,
    extract_batch_precision_contract,
)
from ultralytics.utils.torch_utils import torch_distributed_zero_first
from ultralytics.utils import LOGGER, DEFAULT_CFG, RANK
from ultralytics.nn.mm.pruning.trainer import PrunedTrainerMixin
from ultralytics.nn.tasks import DetectionModel
from ultralytics.data.dataset import YOLOMultiModalImageDataset
from ultralytics.nn.mm.complexity import (
    compute_default_multimodal_complexity_report,
    log_default_complexity,
)
from ultralytics.utils.torch_utils import de_parallel
from ultralytics.utils.patches import torch_load
from ultralytics.nn.mm.utils import (
    extract_x_modality_name_from_data,
    get_modality_path_from_data,
    normalize_modality_token,
    resolve_requested_modality_token,
    resolve_modality_pair,
    set_single_modal_build_metadata_in_ckpt,
    set_x_modality_name_in_ckpt_metadata,
    sync_x_modality_name_to_model,
    validate_single_modal_and_modality_exclusive,
)
from ultralytics.engine.afss import AFSSConfig, AFSSRuntime

def _val_mm_contract(data):
    """val/predict 侧取契约：按 data 配置键控缓存（跨数据集不会串味）。"""
    from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract_cached
    return resolve_multimodal_channel_contract_cached(data=data)



class MultiModalDetectionTrainer(DetectionTrainer):
    _tid = "62306802"
    """
    多模态检测训练器，基于Input字段路由系统的RGB+X模态训练流程。

    核心特色:
    - 支持配置驱动的多模态路由 (通过第5字段: 'RGB', 'X', 'Dual')
    - 早期融合: 6通道RGB+X输入统一处理
    - 中期融合: 独立RGB和X路径特征提取后融合
    - 晚期融合: 高层语义特征融合
    
    这个类继承DetectionTrainer，集成MultiModalRouter实现灵活的多模态数据流控制。
    支持RGB+深度、RGB+热红外等任意X模态组合的完整训练流程。
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """
        初始化多模态检测训练器。
        
        Args:
            cfg (str | DictConfig, optional): 配置文件路径或配置字典
            overrides (dict, optional): 配置覆盖参数
            _callbacks (list, optional): 回调函数列表
        """
        if overrides is None:
            overrides = {}
        validate_single_modal_and_modality_exclusive(overrides)
        overrides.setdefault("task", "detect")  # 仅当子类未设置时默认为detect（如semseg会设置'semseg'）
        super().__init__(cfg, overrides, _callbacks)
        
        # Get modality parameter from standard cfg system (与推理器保持一致)
        # Modality validation is handled by cfg system, no local validation needed
        self.modality = normalize_modality_token(getattr(self.args, "modality", None))
        # 回写 args，确保训练内 validator/copy(args) 看到一致 token
        self.args.modality = self.modality
        
        # Initialize modality-specific attributes
        self.is_dual_modal = self.modality is None
        self.is_modality_ablation = self.modality is not None
        self.is_single_modal = self.is_modality_ablation

        # Initialize logging control flags
        self._multimodal_config_logged = False  # 控制多模态配置日志只记录一次

        # # Log initialization with modality information
        # if self.modality:
        #     LOGGER.info(f"初始化MultiModalDetectionTrainer - 模态消融: {self.modality}-only")
        # else:
        #     LOGGER.info("初始化MultiModalDetectionTrainer - 双模态训练模式")

        # ---- Distillation runtime (lazy-initialized after model is built) ----
        self.distill_runtime = None
        self._distill_student_collector = None
        self._distill_cfg = self._parse_distill_arg()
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

        # ---- 健康/效用分项指标（每 epoch 汇总一次）----
        self._mm_aux_last = {}
        self._mm_aux_vec = {}
        self.add_callback("on_train_epoch_end", self._log_mm_aux_epoch)

    def _sync_afss_task_name(self):
        """Keep AFSS task wiring aligned with trainer task for adapter-based runtime."""
        task_name = str(getattr(self.args, "task", "detect"))
        setattr(self.args, "afss_task_name", task_name)

    def _setup_train(self, world_size):
        """Build model, then initialize distillation runtime if configured."""
        import time
        td = getattr(self, "td", None)

        super()._setup_train(world_size)

        t0 = time.time()
        self._init_distill_runtime()
        # Distillation epoch-level accumulator (always present for safety)
        self._distill_loss_names = ()
        self._distill_epoch_accum = {}
        self._distill_epoch_count = 0
        if self.distill_runtime is not None:
            from ultralytics.nn.mm.distill.adapters import YOLOMMDetectDistillAdapter
            self._distill_adapter = YOLOMMDetectDistillAdapter(
                runtime=self.distill_runtime,
                config=self.distill_runtime.config,
                student_model=de_parallel(self.model),
                trainer=self,
            )
            # Do NOT extend self.loss_names -- progress bar only shows base detection loss.
            # Store distill column names separately for CSV and epoch summary.
            _, mode = self._distill_cfg
            distill_names = []
            if mode in ("output", "both"):
                distill_names.extend(["d_out", "d_out_cls", "d_out_loc"])
            if mode in ("feature", "both"):
                distill_names.extend(["d_feat", "d_feat_fg", "d_feat_bg", "d_feat_cwd", "d_feat_ctx"])
            self._distill_loss_names = tuple(distill_names)
            self.add_callback("on_train_epoch_end", self._log_distill_epoch_summary)
        if td is not None and td.enabled:
            td.log_event("setup.init_distill_runtime", elapsed=time.time() - t0)

    def compute_batch_loss(self, batch):
        """Compute batch loss, injecting distillation loss if enabled.

        Returns only base detection loss items for progress bar display.
        Distill items are accumulated separately for epoch-level summary.
        """
        if self.distill_runtime is None:
            return self.model(batch)

        student_model = de_parallel(self.model)
        self._distill_student_collector.reset()

        td = getattr(self, "td", None)
        if td is None or not td.enabled:
            det_loss, det_items, student_preds = student_model.distill_forward(batch)
            teacher_outputs = self.distill_runtime.run_teachers(batch)
            self._distill_adapter.set_epoch_state(self.epoch, self.epochs)
            student_features = self._distill_student_collector.features
            distill_loss, distill_items = self._distill_adapter.compute_distill_loss(
                student_preds, student_features, teacher_outputs
            )
            total_loss = det_loss + distill_loss
            self._accumulate_distill_items(distill_items)
            return total_loss, det_items

        with td.span("batch.forward.student", sync_cuda=True, epoch=self.epoch):
            det_loss, det_items, student_preds = student_model.distill_forward(batch)

        with td.span("batch.forward.teacher", sync_cuda=True, epoch=self.epoch):
            teacher_outputs = self.distill_runtime.run_teachers(batch)

        self._distill_adapter.set_epoch_state(self.epoch, self.epochs)
        student_features = self._distill_student_collector.features
        with td.span("batch.forward.distill", sync_cuda=True, epoch=self.epoch):
            distill_loss, distill_items = self._distill_adapter.compute_distill_loss(
                student_preds, student_features, teacher_outputs
            )

        total_loss = det_loss + distill_loss
        self._accumulate_distill_items(distill_items)
        return total_loss, det_items

    def _accumulate_distill_items(self, distill_items):
        """Accumulate distill items for epoch-level summary and CSV."""
        _zero = 0.0
        distill_values = {}
        if "d_out" in distill_items:
            distill_values["d_out"] = float(distill_items["d_out"])
            distill_values["d_out_cls"] = float(distill_items.get("distill_output_cls", _zero))
            distill_values["d_out_loc"] = float(distill_items.get("distill_output_loc", _zero))
        if "distill_feature" in distill_items:
            distill_values["d_feat"] = float(distill_items["distill_feature"])
            distill_values["d_feat_fg"] = float(distill_items.get("distill_feature_fg", _zero))
            distill_values["d_feat_bg"] = float(distill_items.get("distill_feature_bg", _zero))
            distill_values["d_feat_cwd"] = float(distill_items.get("distill_feature_cwd", _zero))
            distill_values["d_feat_ctx"] = float(distill_items.get("distill_feature_ctx", _zero))
        for k, v in distill_values.items():
            self._distill_epoch_accum[k] = self._distill_epoch_accum.get(k, 0.0) + v
        self._distill_epoch_count += 1

    def _log_distill_epoch_summary(self, trainer):
        """Callback: log epoch-level distill summary after training batches."""
        if not self._distill_loss_names or self._distill_epoch_count == 0:
            return
        n = self._distill_epoch_count
        parts = [f"{name}={self._distill_epoch_accum.get(name, 0.0) / n:.4f}"
                 for name in self._distill_loss_names]
        LOGGER.info(f"  Distill Epoch {self.epoch + 1}/{self.epochs}: {'  '.join(parts)}")

    def _mm_aux_epoch_means(self):
        """取模型缓存的分项损失与模态统计，返回 (标量均值, 向量均值) 并清空缓存。"""
        model = de_parallel(self.model)
        acc = getattr(model, "_mm_aux_acc", None)
        if not acc:
            return {}, {}
        scalars, vectors = {}, {}
        for k, vs in acc.items():
            if not vs:
                continue
            t = torch.stack(vs)
            if t.dim() == 1:
                scalars[k] = float(t.mean())
            else:
                vectors[k] = [float(x) for x in t.mean(0)]
        acc.clear()
        return scalars, vectors

    def _log_mm_aux_epoch(self, trainer):
        """Callback: 打印健康/效用分项损失与各模态评分（每 epoch 一次）。"""
        self._mm_aux_last, self._mm_aux_vec = self._mm_aux_epoch_means()
        if not self._mm_aux_last:
            return
        m = self._mm_aux_last
        if "det_full" in m:  # 门控融合模型：分视图检测损失 / 偏移场 / 门控权重
            keys = ("det_full", "det_part", "flow", "flow_epe_px", "match", "flow_px", "res_ratio")
            parts = [f"{k}={m[k]:.4f}" for k in keys if k in m]
            if "gate" in self._mm_aux_vec:
                parts.append("gate=[" + ", ".join(f"{v:.3f}" for v in self._mm_aux_vec["gate"]) + "]")
            LOGGER.info(f"  Gate Epoch {self.epoch + 1}/{self.epochs}: {'  '.join(parts)}")
            return
        LOGGER.info(
            f"  Aux Epoch {self.epoch + 1}/{self.epochs}: health={m.get('health', 0.0):.4f} "
            f"util={m.get('util', 0.0):.4f} bal={m.get('bal', 0.0):.4f} aux={m.get('aux', 0.0):.4f}"
        )
        if self._mm_aux_vec:
            parts = []
            for key in ("rho", "u", "w"):
                if key in self._mm_aux_vec:
                    vals = ", ".join(f"{v:.3f}" for v in self._mm_aux_vec[key])
                    parts.append(f"{key}=[{vals}]")
            if parts:
                LOGGER.info(f"  Aux Modalities: {'  '.join(parts)}")

    def save_metrics(self, metrics):
        """Override: inject distill epoch averages into CSV for plotting."""
        if self._distill_loss_names and self._distill_epoch_count > 0:
            n = self._distill_epoch_count
            for name in self._distill_loss_names:
                key = f"train/{name}"
                if key not in metrics:
                    metrics[key] = round(self._distill_epoch_accum.get(name, 0.0) / n, 5)
        # 健康/效用分项：与 distill 同样的 CSV 注入方式
        plain = getattr(de_parallel(self.model), "_mm_aux_plain_keys", ())  # 非损失类统计量不加 _loss 后缀
        for name, value in (getattr(self, "_mm_aux_last", None) or {}).items():
            metrics.setdefault(f"train/{name}" if name in plain else f"train/{name}_loss", round(value, 5))
        # 各模态评分/路由权重：按槽位字母展开为独立列，便于观察分化与塌缩
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for key, vals in (getattr(self, "_mm_aux_vec", None) or {}).items():
            for i, value in enumerate(vals):
                metrics.setdefault(f"train/{key}_{letters[i]}", round(value, 4))
        super().save_metrics(metrics)
        self._distill_epoch_accum = {}
        self._distill_epoch_count = 0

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
        """Callback: refresh AFSS bootstrap epoch selection."""
        if trainer.afss_runtime is not None:
            trainer.afss_runtime.on_train_epoch_start(trainer.epoch)

    def _afss_on_train_epoch_end(self, trainer):
        """Callback: persist AFSS state snapshot and trigger scheduled scoring."""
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

    def _parse_multimodal_config(self):
        """
        解析和验证数据配置文件中的多模态设置。
        
        解析data.yaml中的modalities和models字段，确保配置正确性，
        提供默认配置和友好的错误信息。
        
        优先支持用户指定的 runtime 模态消融参数。
        
        Returns:
            dict: 解析后的多模态配置
            
        Raises:
            ValueError: 当多模态配置不正确时
        """
        if self.modality:
            primary_modality, secondary_modality = resolve_modality_pair(
                getattr(self, "data", None), default_secondary=self._determine_x_modality_from_data()
            )
            if self.modality and self.modality.lower() == primary_modality.lower():
                config = {
                    'models': [primary_modality, secondary_modality],
                    'modalities': {
                        primary_modality: get_modality_path_from_data(self.data, primary_modality),
                        secondary_modality: get_modality_path_from_data(self.data, secondary_modality),
                    },
                }
                LOGGER.info(f"{primary_modality}模态消融，动态确定secondary模态: {secondary_modality}")
            else:
                actual_secondary = resolve_requested_modality_token(
                    self.modality,
                    getattr(self, "data", None),
                    default_x=secondary_modality,
                )
                config = {
                    'models': [primary_modality, actual_secondary],
                    'modalities': {
                        primary_modality: get_modality_path_from_data(self.data, primary_modality),
                        actual_secondary: get_modality_path_from_data(self.data, actual_secondary),
                    },
                }
                if self.modality == "X":
                    LOGGER.info(f"X模态消融: {actual_secondary}-only (从'X'解析)")
                else:
                    LOGGER.info(f"X模态消融: {actual_secondary}-only")
            return config

        config = self._get_default_multimodal_config()

        if not self.data:
            LOGGER.warning("训练器未提供数据配置，使用默认多模态配置: rgb+depth")
            return config

        # N 模态支持：直接使用 config['models']，无需 resolve_modality_pair 限制
        modality_list = config['models']
        if len(modality_list) == 2:
            LOGGER.info(f"✅ 使用用户配置的双模态: {modality_list[0]}[A]+{modality_list[1]}[B]")
        else:
            slot_desc = "+".join(f"{n}[{chr(65 + i)}]" for i, n in enumerate(modality_list))
            LOGGER.info(f"✅ 使用用户配置的 {len(modality_list)} 模态: {slot_desc}")
        return config

    def _get_x_modality_path(self, modality_name):
        """
        获取指定模态的实际路径。
        
        优先从data.yaml的modality字段读取，
        如果不存在则使用默认格式 'images_{modality_name}'。
        
        Args:
            modality_name (str): 模态名称（如 'ir', 'depth', 'thermal'）
            
        Returns:
            str: 模态对应的目录路径
        """
        return get_modality_path_from_data(self.data, modality_name)
    
    def _determine_x_modality_from_data(self):
        """
        智能确定X模态类型，避免硬编码depth。

        优先级:
        1. 从共享解析组件读取已配置的真实X模态
        2. 从数据目录结构推断
        3. 最后使用depth作为默认值

        Returns:
            str: X模态类型标识符
        """
        x_modality = extract_x_modality_name_from_data(getattr(self, "data", None))
        if x_modality != 'unknown':
            LOGGER.info(f"从数据配置解析X模态: {x_modality}")
            return x_modality

        if self.data and 'path' in self.data:
            try:
                import os
                data_path = self.data['path']
                if os.path.exists(data_path):
                    for item in os.listdir(data_path):
                        if item.startswith('images_') and item != 'images':
                            x_modality = item.replace('images_', '')
                            LOGGER.info(f"从目录结构推断X模态: {x_modality}")
                            return x_modality
            except Exception as e:
                LOGGER.debug(f"目录结构推断失败: {e}")

        LOGGER.warning("无法自动确定X模态类型，使用默认值: depth")
        return 'depth'

    def _get_default_multimodal_config(self):
        """
        获取默认的多模态配置，支持 N 模态（优先从数据配置文件读取）。
        
        支持：
        - modality_used：N 模态列表
        - models：N 模态列表（向后兼容）
        - 默认双模态降级（RGB + X）
        
        Returns:
            dict: 默认多模态配置 {'models': [...], 'modalities': {...}}
        """
        # 优先使用 modality_used（N 模态支持）
        if self.data and 'modality_used' in self.data:
            modality_used = self.data['modality_used']
            if isinstance(modality_used, list) and len(modality_used) >= 2:
                # N 模态直接使用，无需 resolve_modality_pair 限制
                resolved_models = modality_used
                LOGGER.info(f"从 modality_used 配置读取 {len(resolved_models)} 模态组合: {resolved_models}")
                return {
                    'models': resolved_models,
                    'modalities': {
                        mod: get_modality_path_from_data(self.data, mod)
                        for mod in resolved_models
                    },
                }

        # 向后兼容：使用 models 字段（N 模态支持）
        if self.data and 'models' in self.data:
            models = self.data['models']
            if isinstance(models, list) and len(models) >= 2:
                # N 模态直接使用，无需 resolve_modality_pair 限制
                resolved_models = models
                LOGGER.info(f"从 models 配置读取 {len(resolved_models)} 模态组合: {resolved_models}")
                return {
                    'models': resolved_models,
                    'modalities': {
                        modality: get_modality_path_from_data(self.data, modality)
                        for modality in resolved_models
                    },
                }

        # 默认降级：双模态（RGB + X）
        rgb_modality, x_modality = resolve_modality_pair(
            getattr(self, "data", None), default_secondary=self._determine_x_modality_from_data()
        )
        config = {
            'models': [rgb_modality, x_modality],
            'modalities': {
                rgb_modality: get_modality_path_from_data(self.data, rgb_modality),
                x_modality: get_modality_path_from_data(self.data, x_modality),
            },
        }
        LOGGER.info(f"生成默认双模态配置: {rgb_modality}+{x_modality}")
        return config

    def _validate_modality_compatibility(self):
        """
        验证用户指定的modality参数与数据配置的兼容性。
        
        Raises:
            ValueError: 当modality参数与可用数据不兼容时
        """
        if not self.modality:
            return

        available_modalities = []
        if hasattr(self, 'multimodal_config') and self.multimodal_config:
            available_modalities = self.multimodal_config.get('models', [])
        elif self.data and 'models' in self.data:
            available_modalities = self.data['models']
        elif self.data and 'modality_used' in self.data:
            available_modalities = self.data['modality_used']

        if available_modalities:
            try:
                resolved = resolve_requested_modality_token(
                    self.modality,
                    available_modalities,
                    strict=True,
                    default_x=resolve_modality_pair(available_modalities)[1],
                )
            except ValueError as exc:
                raise ValueError(
                    f"指定的modality '{self.modality}' 不在可用模态列表中: {available_modalities}。"
                    f"请检查数据配置或modality参数。"
                ) from exc

            if self.modality == "X":
                LOGGER.info(f"✅ 模态兼容性验证通过: '{self.modality}' 映射到 {resolved}")
            else:
                LOGGER.info(f"✅ 模态兼容性验证通过: {self.modality} → {resolved}，可用模态 {available_modalities} 中")
        else:
            LOGGER.warning(f"⚠️  无法验证modality '{self.modality}' 的兼容性，未找到可用模态配置")

    def preprocess_batch(self, batch):
        """多模态感知的预处理。

        Legacy+legacy: 恢复 29e006c^ 语义 — uint8 全通道 /255; float 仅 RGB /255。
        Mixed/high_precision: 按 contract 逐模态处理。
        顺序: to(device) -> contract-aware preprocess -> half() -> multi-scale
        """
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        raw_dtype = batch["img"].dtype  # 捕获原始 dtype（uint8/float）再转 float
        img = batch["img"].float()

        if self.args.debug:
            cond = img[:, :3].max() > 1.5
            LOGGER.warning(
                f"[PLOT-DBG] preprocess condition: img[:,:3].max()={img[:, :3].max():.4f} > 1.5 = {cond}"
            )
            for idx in range(img.shape[0]):
                ri = img[idx, :3]
                xi = img[idx, 3:]
                flag = " *** BLACK ***" if ri.max() < 0.01 else ""
                LOGGER.warning(
                    f"[PLOT-DBG] PRE  idx={idx} | RGB [{ri.min():.4f}, {ri.max():.4f}]{flag} | "
                    f"X [{xi.min():.4f}, {xi.max():.4f}] | dtype={ri.dtype}"
                )

        # contract-driven preprocessing: legacy+legacy 恢复 29e006c^; mixed 按 per-modality 处理
        img = apply_dataset_precision_contract(img, extract_batch_precision_contract(batch), raw_dtype=raw_dtype)
        batch["img"] = img

        # 训练模式 health：随机掉模态子集训练（构建方案 §5.3）。
        # 只改 batch（置零 + avail=0），不动数据集与几何增广；val 不走此路径。
        if bool(getattr(self.args, "jepa", False)) and isinstance(
            batch.get("mm_avail"), torch.Tensor
        ):
            self._apply_subset_dropout(batch)
        # 合成错位（训练专用）：对非参考槽位做随机仿射并记录对齐真值；val 不走此路径。
        if float(getattr(self.args, "mm_misalign_p", 0.0) or 0.0) > 0.0:
            self._apply_misalign(batch)
        if self.args.debug:
            for idx in range(img.shape[0]):
                ri = img[idx, :3]
                xi = img[idx, 3:]
                flag = " *** BLACK ***" if ri.max() < 0.01 else ""
                LOGGER.warning(
                    f"[PLOT-DBG] POST idx={idx} | RGB [{ri.min():.4f}, {ri.max():.4f}]{flag} | "
                    f"X [{xi.min():.4f}, {xi.max():.4f}] | dtype={ri.dtype}"
                )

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

    def _apply_subset_dropout(self, batch):
        """按课程概率逐样本抽子集：被掉槽位数据置零 + mm_avail=0（构建方案 §5.3）。

        - 真实缺失（avail 已 0）不重复抽，直接保留；
        - batch 硬保证至少一个全模态样本；
        - 课程：epoch<10% 全模态 0.90 / <50% 0.50 / 之后 0.30，其余子集均分。
        """

        avail = batch["mm_avail"]
        B, M = avail.shape
        contract = getattr(self, "_mm_contract", None)
        if contract is None or len(contract.slots) != M:
            return
        epoch_frac = min(max(self.epoch / max(self.epochs, 1), 0.0), 1.0)
        probs = curriculum_probs(epoch_frac, n_modalities=M)
        names = list(probs)
        weights = torch.tensor([probs[n] for n in names])
        idx = torch.multinomial(weights, B, replacement=True)
        subsets = [names[i] for i in idx.tolist()]
        # 硬保证：无全模态样本则替换第一个
        full = max(probs, key=lambda s: len(s))
        if full not in subsets:
            subsets[0] = full

        letters = ["R", "E", "T", "D"][:M]
        offsets = [0]
        for ch in contract.modality_channels:
            offsets.append(offsets[-1] + ch)
        drop = torch.zeros_like(avail)
        for b, subset in enumerate(subsets):
            for m in range(M):
                if letters[m] not in subset and avail[b, m] > 0:
                    drop[b, m] = 1.0
        if drop.any():
            img = batch["img"]
            for m in range(M):
                sel = drop[:, m] > 0
                if sel.any():
                    img[sel, offsets[m]:offsets[m + 1]] = 0.0
            batch["mm_avail"] = avail * (1 - drop)
            # 掉线槽位的退化记录清零：缺数据与质量差语义互斥（构建方案 §4.4.3）
            corr = batch.get("mm_corruption")
            if torch.is_tensor(corr):
                batch["mm_corruption"] = corr * (1 - drop).unsqueeze(-1)

    def _apply_misalign(self, batch):
        """合成错位：按比例抽样本，对槽位 A 以外的模态做随机仿射（平移/缩放/旋转），标注仍跟随槽位 A。

        写入 batch：
        - mm_align_theta [B,M,2,3]：把错位模态重采样回槽位 A 坐标系的仿射真值（未错位为恒等）
        - mm_misaligned [B] bool
        前提：数据集本身各模态已配准（真值才成立）。仅在所有模态都可用的样本上施加。
        """
        from ultralytics.nn.mm.gate import mm_random_misalign

        contract = getattr(self, "_mm_contract", None)
        if contract is None or len(contract.slots) < 2:
            return
        img = batch["img"]
        slices, start = [], 0
        for ch in contract.modality_channels:
            slices.append(slice(start, start + ch))
            start += ch
        avail = batch.get("mm_avail")
        eligible = None
        if torch.is_tensor(avail) and avail.shape[1] == len(slices):
            eligible = avail.to(img.device).min(1).values > 0
        img, theta, mis = mm_random_misalign(
            img, slices,
            p=float(self.args.mm_misalign_p),
            translate=float(getattr(self.args, "mm_misalign_translate", 0.05)),
            scale=float(getattr(self.args, "mm_misalign_scale", 0.03)),
            degrees=float(getattr(self.args, "mm_misalign_degrees", 2.0)),
            eligible=eligible,
        )
        batch["img"] = img
        batch["mm_align_theta"] = theta
        batch["mm_misaligned"] = mis

    def build_dataset(self, img_path, mode="train", batch=None):
        """
        构建多模态数据集（契约驱动，Wave 3.6）。

        契约经 ``mm_contract`` 传入数据集；`x_modality/x_modality_dir` 为 deprecated
        兼容参数（Wave 4 删除）。
        """
        self.multimodal_config = self._parse_multimodal_config()
        self._validate_modality_compatibility()

        from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract

        contract = resolve_multimodal_channel_contract(
            data=self.data,
            model_cfg=getattr(self.model, 'yaml', None) if isinstance(getattr(self.model, 'yaml', None), dict) else None,
        )

        # deprecated：仅签名兼容（Wave 4 删除）
        modality_list = self.multimodal_config['models']
        modality_paths = self.multimodal_config['modalities']
        x_modality = modality_list[1] if len(modality_list) >= 2 else 'unknown'
        x_modality_dir = modality_paths.get(x_modality, 'images_unknown') if len(modality_list) >= 2 else 'images_unknown'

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
            mm_contract=contract,
            x_modality=x_modality,  # deprecated, Wave 4 删除
            x_modality_dir=x_modality_dir,  # deprecated, Wave 4 删除
            enable_self_modal_generation=getattr(self.args, 'enable_self_modal_generation', False),
            precision_report_dir=self.save_dir,
        )

    def get_validator(self):
        """
        获取多模态检测验证器。

        Returns:
            MultiModalDetectionValidator: 多模态验证器实例
        """
        # Validator always uses standard detection loss_names (no distill columns).
        # Distillation loss columns are only for training progress bar, set in
        # _setup_train after runtime init.
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")

        # 延迟导入避免循环依赖
        from ultralytics.models.yolo.multimodal.val import MultiModalDetectionValidator

        return MultiModalDetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks
        )

    def plot_training_samples(self, batch, ni):
        """
        绘制多模态训练样本 — 改为薄包装，全部委托 MultiModalPlotter。

        支持：
        - 多模态训练（未传 modality）：输出 RGB、X 与并排对比图
        - 模态消融（传入 modality）：rgb 仅输出 RGB；X 仅输出对应 X 模态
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
            paths=batch["im_file"], batch_ni=ni,
            threaded=True,  # 异步绘图，恢复旧版 @threaded 行为，避免阻塞训练循环
        )

    def plot_metrics(self):
        """
        绘制多模态训练指标图表。

        继承父类的指标绘制功能，添加多模态特定的指标可视化。
        """
        from ultralytics.utils.plotting import plot_distill_results

        # 调用父类的指标绘制（生成标准 results.png）
        super().plot_metrics()

        # 蒸馏训练时生成独立的蒸馏指标图
        if self._distill_cfg is not None:
            plot_distill_results(file=self.csv, family="yolomm", on_plot=self.on_plot)

        LOGGER.info("多模态训练指标绘制完成")
    
    def get_model(self, cfg=None, weights=None, verbose=True):
        """
        获取多模态检测模型，确保使用正确的通道数。
        
        重写父类方法以支持多模态输入的动态通道数配置。
        
        Args:
            cfg (str, optional): 模型配置文件路径
            weights (str, optional): 预训练权重路径
            verbose (bool): 是否打印详细信息
            
        Returns:
            DetectionModel: 配置了正确通道数的检测模型
        """
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import RANK
        
        # 契约只解析一次；Router 与构网复用同一对象（决策 §3）
        from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract

        contract = resolve_multimodal_channel_contract(data=self.data, model_cfg=cfg)
        self._mm_contract = contract
        # mode 校验：health 训练要求契约含 availability mask（子集掉线依赖它生效）
        if bool(getattr(self.args, "jepa", False)):
            if contract.mask_channels <= 0:
                raise ValueError(
                    "mode='health' 需要契约 mm_use_mask=true（mask_channels>0）的模型；"
                    "请在 data.yaml 设置 mm_use_mask: true，或改用 mode='standard'"
                )
            if contract.is_multimodal_model and len(contract.slots) < 2:
                raise ValueError("mode='health' 需要多模态（>=2 槽位）模型")
        channels = contract.input_ch
        if verbose and RANK in {-1, 0}:
            tag = "消融" if self.modality else "多模态"
            modal_info = " + ".join(
                f"{name}({slot},{ch}ch)" for slot, name, ch in zip(contract.slots, contract.modality_names, contract.modality_channels)
            )
            mask_info = f" + mask({contract.mask_channels}ch)" if contract.mask_channels else ""
            LOGGER.info(f"{tag}模型初始化: {modal_info}{mask_info} = input {channels}ch")

        # 构建多模态 cfg_dict（契约随 cfg_dict 下发；single_modal 注入仍在此处）
        from ultralytics.nn.mm.utils import prepare_multimodal_build_cfg

        cfg_dict = prepare_multimodal_build_cfg(cfg, self.data, self.args, LOGGER, contract=contract)
        model = DetectionModel(cfg_dict, nc=self.data["nc"], ch=channels, verbose=verbose and RANK == -1)

        # 构网后只断言：通道契约必须一致（决策 §3.3）
        router = getattr(model, 'multimodal_router', None) or getattr(model, 'mm_router', None)
        if router is not None:
            router.assert_contract_matches(contract)
            router.update_dataset_config(self.data, update_x_channels=False)
        # 注入运行时模态消融参数到路由器
        if hasattr(model, 'mm_router') and model.mm_router and self.modality:
            # 仅设置参数，不在训练预处理阶段做置零/拼接，统一由路由处理
            model.mm_router.set_runtime_params(
                self.modality,
                strategy=getattr(self.args, 'ablation_strategy', None),
                seed=getattr(self.args, 'seed', None),
            )
        # 健康-效用模型：切换为 MMHealthDetectionModel（模块级类，可 pickle；构建方案 §5.1）
        from ultralytics.nn.mm.health import MMHealthFusion
        from ultralytics.nn.tasks import MMHealthDetectionModel
        if any(isinstance(m, MMHealthFusion) for m in model.modules()):
            model = MMHealthDetectionModel.from_detection_model(model)
            # 分项损失量级开关：False=保持历史广播量级（不改变现有训练行为）
            model.mm_extra_batch_scale = bool(getattr(self.args, "mm_extra_batch_scale", False))
            model.mm_util_tau = float(getattr(self.args, "mm_util_tau", 1.0) or 1.0)
            # 共享辅助检测头：必须在 load(weights) 之前注入，参数才会进入优化器/EMA/ckpt
            if bool(getattr(self.args, "mm_aux", False)):
                from ultralytics.nn.mm.health import MMAuxDetectHead

                fusions = [m for m in model.modules() if isinstance(m, MMHealthFusion)]
                det_head = model.model[-1]
                model.mm_aux_head = MMAuxDetectHead(
                    [f.fuse.in_channels for f in fusions],
                    int(getattr(det_head, "nc", self.data["nc"])),
                    int(getattr(det_head, "reg_max", 16)),
                )
                if verbose and RANK in {-1, 0}:
                    LOGGER.info(
                        f"MultiModal: 注入共享辅助检测头 chs={[f.fuse.in_channels for f in fusions]} "
                        f"nc={int(getattr(det_head, 'nc', self.data['nc']))} reg_max={int(getattr(det_head, 'reg_max', 16))}"
                    )
            if verbose and RANK in {-1, 0}:
                LOGGER.info("MultiModal: 检测到 MMHealthFusion，启用 health/utility/balance 损失")

        # 门控融合模型：切换为 MMGateDetectionModel（多视图检测损失 + 偏移场监督）
        from ultralytics.nn.mm.gate import MMGateFusion
        from ultralytics.nn.tasks import MMGateDetectionModel
        has_gate = any(isinstance(m, MMGateFusion) for m in model.modules())
        if bool(getattr(self.args, "mm_views", False)) and not has_gate:
            raise ValueError("mm_views=True 需要含 MMGateFusion 的模型（如 yolo11n-mm-gate-dual.yaml）")
        if has_gate:
            model = MMGateDetectionModel.from_detection_model(model)
            model.mm_views = bool(getattr(self.args, "mm_views", False))
            model.mm_view_weight = float(getattr(self.args, "mm_view_weight", 1.0))
            model.mm_flow_weight = float(getattr(self.args, "mm_flow_weight", 1.0))
            model.mm_match_weight = float(getattr(self.args, "mm_match_weight", 0.0) or 0.0)
            if verbose and RANK in {-1, 0}:
                from ultralytics.nn.mm.gate import MMCorrAlign

                n_align = sum(1 for m in model.modules() if isinstance(m, MMGateFusion) and m.align is not None)
                n_corr = sum(1 for m in model.modules() if isinstance(m, MMCorrAlign))
                LOGGER.info(
                    f"MultiModal: 检测到 MMGateFusion（真值监督对齐层 {n_align} 个，相关性对齐层 {n_corr} 个），"
                    f"mm_views={model.mm_views} view_weight={model.mm_view_weight} "
                    f"misalign_p={float(getattr(self.args, 'mm_misalign_p', 0.0) or 0.0)} "
                    f"match_weight={model.mm_match_weight}"
                )

        if weights:
            model.load(weights)

        sync_x_modality_name_to_model(model, extract_x_modality_name_from_data(getattr(self, "data", None)))

        try:
            imgsz = int(getattr(self.args, "imgsz", 640))
            report = compute_default_multimodal_complexity_report(model, imgsz=imgsz)
            log_default_complexity(model, report, LOGGER)
        except Exception as e:
            LOGGER.warning(f"模型复杂度统计失败（可忽略，不影响训练）：{e}")
        
        return model

    def save_model(self):
        """
        保存多模态模型，包含模态配置信息。

        重写父类方法，确保多模态配置信息被正确保存。
        """
        # 调用父类的模型保存
        super().save_model()

        # 保存多模态配置到模型检查点
        x_modality_name = extract_x_modality_name_from_data(getattr(self, "data", None))
        ckpt = torch_load(self.last, map_location='cpu')
        set_x_modality_name_in_ckpt_metadata(ckpt, x_modality_name)
        from ultralytics.nn.mm.utils import set_mm_contract_in_ckpt
        set_mm_contract_in_ckpt(ckpt, getattr(self, '_mm_contract', None))
        set_single_modal_build_metadata_in_ckpt(ckpt, model=self.model, args=self.args)
        if hasattr(self, 'multimodal_config'):
            ckpt['multimodal_config'] = self.multimodal_config
        ckpt['modality'] = self.modality  # 保存 runtime 模态消融信息
        torch.save(ckpt, self.last)

        # 如果存在best模型，也更新它
        if self.best.exists():
            ckpt_best = torch_load(self.best, map_location='cpu')
            set_x_modality_name_in_ckpt_metadata(ckpt_best, x_modality_name)
            set_mm_contract_in_ckpt(ckpt_best, getattr(self, '_mm_contract', None))
            set_single_modal_build_metadata_in_ckpt(ckpt_best, model=self.model, args=self.args)
            if hasattr(self, 'multimodal_config'):
                ckpt_best['multimodal_config'] = self.multimodal_config
            ckpt_best['modality'] = self.modality
            torch.save(ckpt_best, self.best)

    def final_eval(self):
        """
        执行最终评估，包含多模态特定的评估指标。

        注意：父类final_eval()没有返回值，所以这里主要是执行评估并记录多模态信息。
        """
        # 执行标准评估（父类方法没有返回值）
        super().final_eval()
        if not getattr(self, "_checkpoint_written", False) or getattr(self, "validator", None) is None:
            return

        # 导出 LLM 友好的 JSON 格式验证结果
        from ultralytics.utils.llm_export import export_final_val_llm_json

        try:
            export_final_val_llm_json(self)
        except Exception as e:
            LOGGER.warning(f"LLM JSON export failed: {e}")

        # 记录多模态特定信息
        if hasattr(self, 'multimodal_config') and self.multimodal_config:
            # 记录模态信息
            models_list = self.multimodal_config['models']
            if self.modality:
                LOGGER.info(f"最终评估完成 - 模态消融: {self.modality}-only")
            elif len(models_list) > 2:
                LOGGER.info(f"最终评估完成 - 多模态训练: {'+'.join(models_list)}")
            else:
                _rgb_modality, x_modality = resolve_modality_pair(models_list, strict=True)
                LOGGER.info(f"最终评估完成 - 双模态训练: {_rgb_modality}+{x_modality}")
        else:
            LOGGER.info("最终评估完成 - 多模态训练")

    # ---- Distillation helpers ------------------------------------------------

    def _parse_distill_arg(self):
        """Parse ``self.args.distill`` and return ``(yaml_path, mode)`` or None."""
        distill = getattr(self.args, "distill", None)
        if distill is None:
            return None
        if not isinstance(distill, (list, tuple)) or len(distill) != 2:
            raise ValueError(
                "distill must be [yaml_path, mode] (list/tuple of length 2), "
                f"got {type(distill).__name__}: {distill}"
            )
        yaml_path, mode = str(distill[0]), str(distill[1]).lower()
        if mode not in ("output", "feature", "both"):
            raise ValueError(f"distill mode must be output/feature/both, got '{mode}'")
        LOGGER.info(f"Distillation enabled: yaml={yaml_path}, mode={mode}")
        return yaml_path, mode

    def _init_distill_runtime(self):
        """Build distill runtime after student model is available (called in train())."""
        if self._distill_cfg is None:
            return
        yaml_path, mode = self._distill_cfg
        from ultralytics.nn.mm.distill.schema import load_distill_config
        from ultralytics.nn.mm.distill.runtime import DistillRuntime

        config = load_distill_config(yaml_path)
        student = de_parallel(self.model)
        self.distill_runtime = DistillRuntime(
            config=config,
            mode=mode,
            family="yolomm",
            student_model=student,
            device=student.device if hasattr(student, 'device') else next(student.parameters()).device,
        )
        self._distill_student_collector = self.distill_runtime.register_student_hooks(student)


# ---------------------------------------------------------------------------
# Pruned model fine-tuning
# ---------------------------------------------------------------------------

def require_pruned_checkpoint(ckpt: dict) -> dict:
    """Validate that a checkpoint carries the minimal pruned marker.

    Args:
        ckpt: Loaded checkpoint dict.

    Returns:
        The ``prune_info`` sub-dict.

    Raises:
        ValueError: If the checkpoint is not a valid pruned checkpoint.
    """
    prune_info = ckpt.get("prune_info")
    if not isinstance(prune_info, dict) or prune_info.get("is_pruned") is not True:
        raise ValueError(
            'finetrain 仅接受带 `prune_info={"is_pruned": True}` 的剪枝权重。'
        )
    return prune_info

class PrunedMultiModalDetectionTrainer(PrunedTrainerMixin, MultiModalDetectionTrainer):
    """Detect-task pruned finetune trainer. Other tasks use make_pruned_trainer_class()."""
