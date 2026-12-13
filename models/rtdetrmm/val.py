# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
RT-DETR MultiModal validator module.

This module provides the RTDETRMMValidator class for validating multi-modal RT-DETR models
with support for RGB+X modality inputs.
"""

import os
import json
import numpy as np
import torch
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.multimodal.precision_contract import (


    apply_dataset_precision_contract,
    extract_batch_precision_contract,
)
from ultralytics.utils import LOGGER, colorstr, TQDM
from ultralytics.utils.torch_utils import de_parallel
from ultralytics.utils.ops import Profile
from copy import copy
from ultralytics.nn.mm.complexity import (
    compute_default_multimodal_complexity_report,
    log_default_complexity,
)
from ultralytics.nn.mm.utils import (
    extract_x_modality_name_from_data,
    get_modality_path_from_data,
    get_runtime_x_modality_name,
    normalize_modality_token,
    resolve_requested_modality_token,
    resolve_modality_pair,
)
from ultralytics.engine.afss.tasks.detect import build_detect_afss_score_row

def _contract_from_model(model):
    """Return the contract carried by a model/router, if available."""
    if model is None:
        return None
    for candidate in (model, getattr(model, "model", None)):
        if candidate is None:
            continue
        router = getattr(candidate, "mm_router", None) or getattr(candidate, "multimodal_router", None)
        contract = getattr(router, "contract", None)
        if contract is not None:
            return contract
    return None


def _val_mm_contract(data, model=None):
    """val/predict 侧取契约：优先模型 router 契约，其次按 data 配置键控缓存。"""
    contract = _contract_from_model(model)
    if contract is not None:
        return contract
    from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract_cached
    return resolve_multimodal_channel_contract_cached(data=data)



class RTDETRMMValidator(DetectionValidator):
    _tid = "62306802"
    """
    A validator class for RT-DETR MultiModal (RTDETRMM) object detection models.

    This class extends RTDETRValidator to support multi-modal inputs (RGB + X modality)
    during the validation process. It handles evaluation metrics and performance assessment
    for multi-modal RT-DETR models.

    Attributes:
        args: Validation arguments and settings.
        model: The RTDETRMM model being validated.
        dataloader: Multi-modal validation dataloader.
        metrics: Validation metrics for multi-modal detection.

    Methods:
        preprocess: Preprocess batch data for multi-modal validation.
        init_metrics: Initialize metrics for multi-modal evaluation.
        get_dataloader: Create multi-modal validation dataloader.

    Examples:
        >>> validator = RTDETRMMValidator(args={'data': 'multimodal-dataset.yaml'})
        >>> validator(model=rtdetrmm_model)
    """

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        """
        Initialize RTDETRMMValidator for multi-modal validation.

        Args:
            dataloader: Multi-modal validation dataloader.
            save_dir (Path, optional): Directory to save validation results.
            pbar (tqdm, optional): Progress bar for validation.
            args (SimpleNamespace): Validation configuration arguments.
            _callbacks (list, optional): List of callback functions.
        """
        # Note: pbar 参数仅用于接口兼容，不传递给父类
        super().__init__(dataloader, save_dir, args, _callbacks)

        # Detect multimodal mode
        self.is_multimodal = self._detect_multimodal_mode()

        # Get modality parameter from args (consistent with trainer)
        if args:
            if isinstance(args, dict):
                self.modality = args.get('modality', None)
            else:
                self.modality = getattr(args, 'modality', None)
        else:
            self.modality = None

        # 仅对 rgb/x token 做归一化：rgb/RGB→RGB、x/X→X（其它模态名保持原样）
        self.modality = normalize_modality_token(self.modality)
        # 回写 args/self.args，确保训练内 copy(args) 与后续读取一致
        if args is not None:
            if isinstance(args, dict):
                args["modality"] = self.modality
            else:
                setattr(args, "modality", self.modality)
        if hasattr(self, "args") and self.args is not None:
            if isinstance(self.args, dict):
                self.args["modality"] = self.modality
            else:
                setattr(self.args, "modality", self.modality)

        # Initialize multimodal configuration (parsed later when data is available)
        self.multimodal_config = None
        self._resolved_contract = None

        # # Log initialization status
        # if self.is_multimodal:
        #     LOGGER.info(f"{colorstr('RTDETRMMValidator')}: 多模态验证模式已启用")
        #     if self.modality:
        #         LOGGER.info(f"单模态消融验证: {colorstr(self.modality)}")
        #     else:
        #         LOGGER.info("双模态验证模式")
        # RTDETRMMValidator 为多模态家族专用，严格 Fail-Fast（不做降级）

    def _detect_multimodal_mode(self) -> bool:
        """
        Detect if this is a multimodal validation session.
        
        RTDETRMMValidator is designed for multi-modal validation only.
        Always return True for data-driven configuration.

        Returns:
            bool: True (always enable multimodal mode)
        """
        return True

    @property
    def is_dual_modal(self) -> bool:
        """Check if in dual-modal mode"""
        return self.is_multimodal and self.modality is None

    @property
    def is_single_modal(self) -> bool:
        """Check if in single-modal mode"""
        return self.is_multimodal and self.modality is not None

    def _get_non_distill_loss_names(self, trainer):
        """Return validation loss names with all distillation-only items removed."""
        _DISTILL_PREFIXES = ('distill_', 'd_out', 'd_feat')
        return [
            name
            for name in getattr(trainer, 'loss_names', ())
            if not any(str(name).startswith(p) for p in _DISTILL_PREFIXES)
        ]

    def _label_val_loss_items(self, loss_items: torch.Tensor, prefix: str = "val"):
        """Build a labeled validation loss dict without relying on trainer.loss_names shape."""
        keys = [f"{prefix}/{x}" for x in getattr(self, '_val_loss_names', ())]
        values = [round(float(x), 5) for x in loss_items]
        return dict(zip(keys, values))

    def _get_complexity_flag(self, name: str, default: bool = False) -> bool:
        """Read complexity handshake flag from model or trainer args (private attrs only)."""
        from ultralytics.utils.torch_utils import (
            MM_COMPLEXITY_OWNER_EMITTED, MM_COMPLEXITY_OWNER_PENDING, MM_COMPLEXITY_DIRECT_INGRESS,
        )
        flag_map = {
            "mm_complexity_owner_emitted": MM_COMPLEXITY_OWNER_EMITTED,
            "mm_complexity_owner_pending": MM_COMPLEXITY_OWNER_PENDING,
            "mm_complexity_direct_ingress": MM_COMPLEXITY_DIRECT_INGRESS,
        }
        attr = flag_map.get(name, f"_mm_{name}")
        # 优先从 model/trainer 读私有属性
        for source in (getattr(self, 'model', None), getattr(self, 'trainer', None)):
            if source is not None:
                val = getattr(source, attr, None)
                if val is not None:
                    return bool(val)
        return default

    def _set_complexity_flag(self, name: str, value: bool) -> None:
        """Write complexity handshake flag to model (private attr only, never to args dict)."""
        from ultralytics.utils.torch_utils import (
            MM_COMPLEXITY_OWNER_EMITTED, MM_COMPLEXITY_OWNER_PENDING, MM_COMPLEXITY_DIRECT_INGRESS,
        )
        flag_map = {
            "mm_complexity_owner_emitted": MM_COMPLEXITY_OWNER_EMITTED,
            "mm_complexity_owner_pending": MM_COMPLEXITY_OWNER_PENDING,
            "mm_complexity_direct_ingress": MM_COMPLEXITY_DIRECT_INGRESS,
        }
        attr = flag_map.get(name, f"_mm_{name}")
        for target in (getattr(self, 'model', None), getattr(self, 'trainer', None)):
            if target is not None:
                setattr(target, attr, value)

    @staticmethod
    def _unwrap_complexity_model(model: Any) -> Any:
        """Prefer the underlying PyTorch model for complexity accounting when AutoBackend wraps it."""
        if hasattr(model, "pt") and getattr(model, "pt", False) and hasattr(model, "model"):
            return getattr(model, "model", None) or model
        return model

    def _maybe_log_direct_ingress_complexity(self, model: Any, imgsz: int) -> None:
        """Own the human-visible summary only when validation bypasses model-level owners."""
        owner_emitted = self._get_complexity_flag("mm_complexity_owner_emitted", default=False)
        owner_pending = self._get_complexity_flag("mm_complexity_owner_pending", default=False)
        direct_ingress = self._get_complexity_flag("mm_complexity_direct_ingress", default=not self.training)
        if owner_emitted or owner_pending or not direct_ingress:
            return

        complexity_model = self._unwrap_complexity_model(model)
        if complexity_model is None:
            return

        try:
            report = compute_default_multimodal_complexity_report(complexity_model, imgsz=imgsz)
            log_default_complexity(complexity_model, report, LOGGER)
        except Exception as e:
            LOGGER.warning(f"RTDETRMMValidator: 复杂度摘要输出失败（可忽略，不影响验证）：{e}")
            return

        self._set_complexity_flag("mm_complexity_owner_emitted", True)
        self._set_complexity_flag("mm_complexity_owner_pending", False)
        self._set_complexity_flag("mm_complexity_direct_ingress", False)

    def __call__(self, trainer=None, model=None):
        """
        执行多模态RT-DETR验证过程，支持动态通道数warmup。
        
        重写基类方法以支持动态通道数warmup和多模态数据处理。
        参考YOLOMM的实现但改进为支持动态Xch配置。
        
        Args:
            trainer: Training instance (if called during training)
            model: Model to validate (if called independently)
            
        Returns:
            dict: Validation metrics
        """
        self.training = trainer is not None
        augment = self.args.augment and (not self.training)
        
        if self.training:
            self.device = trainer.device
            # 关键修复：从trainer获取data配置（包含更新后的channels）
            if self.data is None:
                self.data = trainer.data
            # force FP16 val during training
            self.args.half = self.device.type != "cpu" and trainer.amp
            model = trainer.ema.ema or trainer.model
            model = model.half() if self.args.half else model.float()
            self._val_loss_names = self._get_non_distill_loss_names(trainer)
            self.loss = torch.zeros(len(self._val_loss_names), device=trainer.device, dtype=trainer.loss_items.dtype)
            self.args.plots &= trainer.stopper.possible_stop or (trainer.epoch == trainer.epochs - 1)
            model.eval()
            # 注入runtime模态参数到路由器（训练态）
            if hasattr(model, 'mm_router') and model.mm_router and self.modality:
                model.mm_router.set_runtime_params(
                    self.modality,
                    strategy=getattr(self.args, 'ablation_strategy', None),
                    seed=getattr(self.args, 'seed', None),
                )
        else:
            # 独立验证模式：使用传入的模型或加载模型
            from ultralytics.utils import callbacks, emojis
            from ultralytics.utils.checks import check_imgsz
            from ultralytics.nn.autobackend import AutoBackend
            from ultralytics.utils.torch_utils import select_device
            from ultralytics.data.utils import check_det_dataset
            
            callbacks.add_integration_callbacks(self)
            model = AutoBackend(
                weights=model or self.args.model,
                device=select_device(self.args.device, self.args.batch),
                dnn=self.args.dnn,
                data=self.args.data,
                fp16=self.args.half,
            )
            self.device = model.device  # update device
            self.args.half = model.fp16  # update half
            stride, pt, jit, engine = model.stride, model.pt, model.jit, model.engine
            imgsz = check_imgsz(self.args.imgsz, stride=stride)
            if engine:
                self.args.batch = model.batch_size
            elif not pt and not jit:
                self.args.batch = model.metadata.get("batch", 1)
                LOGGER.info(f"Setting batch={self.args.batch} for RT-DETR validation")

            self._maybe_log_direct_ingress_complexity(model, int(imgsz))

            if str(self.args.data).split(".")[-1] in {"yaml", "yml"}:
                # 如果没有data配置，从args.data加载
                if not hasattr(self, 'data') or self.data is None:
                    self.data = check_det_dataset(self.args.data)
            else:
                raise FileNotFoundError(emojis(f"Dataset '{self.args.data}' for task={self.args.task} not found ❌"))

            if self.device.type in {"cpu", "mps"}:
                self.args.workers = 0  # faster CPU val as time dominated by inference, not dataloading
            if not pt:
                self.args.rect = False
            self.stride = model.stride  # used in get_dataloader() for padding
            self._resolved_contract = _val_mm_contract(self.data, model=model)
            _split_path = self.data.get(self.args.split)
            if _split_path is None:
                raise ValueError(
                    f"val: data.yaml 不含 split '{self.args.split}'（现有字段: train={self.data.get('train')!r}, "
                    f"val={self.data.get('val')!r}, test={self.data.get('test')!r}）。"
                    f"请在 data.yaml 添加该 split 或改用 --split val。"
                )
            self.dataloader = self.dataloader or self.get_dataloader(_split_path, self.args.batch)

            model.eval()
            # 注入runtime模态参数到路由器（仅在PyTorch后端）
            try:
                if hasattr(model, 'pt') and model.pt and hasattr(model, 'model') and hasattr(model.model, 'mm_router') and model.model.mm_router and self.modality:
                    model.model.mm_router.set_runtime_params(
                        self.modality,
                        strategy=getattr(self.args, 'ablation_strategy', None),
                        seed=getattr(self.args, 'seed', None),
                    )
            except Exception:
                pass
            
            # 契约驱动 warmup（Wave 4）：通道只来自契约
            mm_c = self._resolved_contract
            total_channels = mm_c.fused_ch
            LOGGER.info(f"执行{total_channels}通道多模态RT-DETR模型warmup ({'+'.join(mm_c.modality_names)})")
            model.warmup(imgsz=(1 if pt else self.args.batch, total_channels, imgsz, imgsz))

        self._resolved_contract = _val_mm_contract(self.data, model=model)

        # 继续执行标准验证流程
        self.run_callbacks("on_val_start")
        dt = (
            Profile(device=self.device),
            Profile(device=self.device),
            Profile(device=self.device),
            Profile(device=self.device),
        )
        bar = TQDM(self.dataloader, desc=self.get_desc(), total=len(self.dataloader))
        self.init_metrics(de_parallel(model))
        self.jdict = []  # empty before each val
        for batch_i, batch in enumerate(bar):
            self.run_callbacks("on_val_batch_start")
            self.batch_i = batch_i
            # Preprocess
            with dt[0]:
                batch = self.preprocess(batch)

            # Inference
            with dt[1]:
                preds = model(batch["img"], augment=augment)

            # Loss
            with dt[2]:
                if self.training:
                    loss_items = model.loss(batch, preds)[1]
                    if loss_items.numel() != len(self._val_loss_names):
                        raise RuntimeError(
                            f"Validation loss dimension mismatch: got {loss_items.numel()} items from model.loss(), "
                            f"but validator expects {len(self._val_loss_names)} non-distill items {self._val_loss_names}."
                        )
                    self.loss += loss_items

            # Postprocess
            with dt[3]:
                preds = self.postprocess(preds)

            self.update_metrics(preds, batch)
            if self.args.plots and batch_i < 3:
                self.plot_val_samples(batch, batch_i)
                self.plot_predictions(batch, preds, batch_i)

            self.run_callbacks("on_val_batch_end")
        stats = self.get_stats()
        self.check_stats(stats)
        self.speed = dict(zip(self.speed.keys(), (x.t / len(self.dataloader) * 1E3 for x in dt)))
        self.finalize_metrics()
        self.print_results()
        self.run_callbacks("on_val_end")
        if self.training:
            model.float()
            results = {**stats, **self._label_val_loss_items(self.loss.cpu() / len(self.dataloader), prefix="val")}
            return {k: round(float(v), 5) for k, v in results.items()}
        else:
            LOGGER.info("Speed: %.1fms preprocess, %.1fms inference, %.1fms loss, %.1fms postprocess per image" %
                       tuple(self.speed.values()))
            if self.args.save_json and self.jdict:
                with open(str(self.save_dir / "predictions.json"), "w") as f:
                    LOGGER.info(f"Saving {f.name}...")
                    json.dump(self.jdict, f)  # flatten and save
                stats = self.eval_json(stats)  # update stats
            if self.args.plots or self.args.save_json:
                LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}")
            return stats

    def build_dataset(self, img_path, mode="val", batch=None):
        """
        Build multi-modal dataset using YOLOMultiModalImageDataset.

        This method follows YOLOMM's successful pattern by overriding build_dataset
        to ensure proper initialization timing and data access for validation.

        Args:
            img_path (str): Path to images
            mode (str): Dataset mode ('val', 'test')
            batch (int, optional): Batch size for validation

        Returns:
            Dataset: YOLOMultiModalImageDataset for multi-modal, standard dataset otherwise
        """
        if not self.is_multimodal:
            # Fall back to standard RT-DETR dataset
            return super().build_dataset(img_path, mode, batch)

        # Get model stride parameter (consistent with DetectionValidator)
        stride = getattr(self, 'stride', None) or 32
        if hasattr(self, 'model') and self.model:
            stride = max(int(de_parallel(self.model).stride.max() if hasattr(self.model, 'stride') else 0), 32)

        # Lazy loading: parse multi-modal configuration on demand
        if self.multimodal_config is None:
            self.multimodal_config = self._parse_multimodal_config()
            LOGGER.info(f"多模态验证配置解析完成 - 模态: {self.multimodal_config['models']}")

        # Use parsed modality configuration (N-modal; no pair flattening)
        modalities = self.multimodal_config['models']
        modalities_dict = self.multimodal_config['modalities']

        # x_modality/x_modality_dir 仅保留 deprecated 显示值；真实加载由契约槽位驱动
        x_modality = modalities[1] if len(modalities) == 2 else "+".join(modalities[1:])
        x_modality_dir = modalities_dict.get(modalities[1]) if len(modalities) >= 2 else None

        # 数据集路径/模态名以 data.yaml 契约为准；模型契约仅用于通道路由与 warmup。
        # 这样旧 ckpt 的泛化槽位名不会覆盖 data.yaml 的真实目录名。
        contract = _val_mm_contract(self.data)
        if contract is None:
            contract = getattr(self, "_resolved_contract", None) or getattr(self, "_mm_contract", None)

        LOGGER.info(f"构建多模态验证数据集 - 模式: {mode}, 路径: {img_path}, 模态: {modalities}")

        # If single-modal validation is enabled, log modality info and validate compatibility
        if self.modality:
            self._validate_modality_compatibility()
            LOGGER.info(f"启用单模态验证: {self.modality}-only，将应用智能模态填充")

        # Call build_yolo_dataset with multi_modal_image=True to enable multi-modal dataset
        return build_yolo_dataset(
            self.args, img_path, batch, self.data,
            mode=mode,
            rect=False,  # RT-DETR validation uses fixed-shape inference (align with RTDETRValidator)
            stride=stride,
            multi_modal_image=True,  # Key parameter: enable YOLOMultiModalImageDataset
            mm_contract=contract,
            x_modality=x_modality,  # deprecated, Wave 4 删除
            x_modality_dir=x_modality_dir,  # deprecated, Wave 4 删除
            modalities=modalities,  # Pass modality configuration (backward compatibility)
            precision_report_dir=self.save_dir,
        )

    def postprocess(self, preds):
        """
        RT-DETR 输出后处理（独立拷贝版，避免依赖 ultralytics.models.rtdetr.*）。

        Args:
            preds (torch.Tensor | list | tuple): 原始预测输出。

        Returns:
            List[Dict[str, torch.Tensor]]: 每张图像的预测字典，包含 bboxes/conf/cls。
        """
        if not isinstance(preds, (list, tuple)):  # list for PyTorch inference but list[0] Tensor for export inference
            preds = [preds, None]

        bs, _, nd = preds[0].shape
        bboxes, scores = preds[0].split((4, nd - 4), dim=-1)
        # RT-DETR bbox 默认是归一化 xywh（0-1）。如果输入不是方形（如 rect=True），必须用实际 (h,w) 缩放。
        # 这里优先使用 preprocess() 记录的本批次推理尺寸，避免只按单一 imgsz 缩放导致 bbox 严重错位。
        imgsz_hw = getattr(self, "_imgsz_hw", None)
        if imgsz_hw is not None and len(imgsz_hw) == 2:
            h, w = int(imgsz_hw[0]), int(imgsz_hw[1])
            scale = torch.tensor([w, h, w, h], device=bboxes.device, dtype=bboxes.dtype)
            bboxes = bboxes * scale
        else:
            bboxes = bboxes * float(self.args.imgsz)

        # outputs: list[Tensor(N,6)] where 6=(x1,y1,x2,y2,conf,cls)
        outputs = [torch.zeros((0, 6), device=bboxes.device)] * bs
        from ultralytics.utils import ops as _ops

        for i, bbox in enumerate(bboxes):  # (num_queries, 4)
            bbox = _ops.xywh2xyxy(bbox)
            score, cls = scores[i].max(-1)  # (num_queries,)
            pred = torch.cat([bbox, score[..., None], cls[..., None]], dim=-1)
            pred = pred[score.argsort(descending=True)]
            outputs[i] = pred[score > self.args.conf]

        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5]} for x in outputs]

    def init_metrics(self, model):
        """Initialize metrics and capture runtime X modality name from loaded weights."""
        super().init_metrics(model)
        self.x_modality_name = get_runtime_x_modality_name(model)

    def preprocess(self, batch):
        """
        Preprocess batch data for multi-modal validation.

        Uses shared dtype policy instead of inheriting blanket all-channel /255
        from the parent DetectionValidator. Ensures consistency with the training
        phase preprocessing pipeline.

        Args:
            batch (dict): Batch data containing images and labels

        Returns:
            dict: Preprocessed batch data
        """
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        raw_dtype = batch["img"].dtype

        if not self.is_multimodal:
            # Non-multimodal: standard preprocessing
            batch["img"] = (batch["img"].half() if self.args.half else batch["img"].float()) / 255.0
        else:
            # Multimodal: contract-driven preprocessing
            # legacy+legacy 恢复 29e006c^; mixed 按 per-modality 处理
            img = batch["img"].float()
            img = apply_dataset_precision_contract(img, extract_batch_precision_contract(batch), raw_dtype=raw_dtype)
            batch["img"] = img
            if self.args.half:
                from ultralytics.nn.mm.utils import check_tensor_dtype_for_half
                check_tensor_dtype_for_half(batch["img"], context="RTDETRMM validation preprocess")
                batch["img"] = batch["img"].half()

        for k in ("batch_idx", "cls", "bboxes"):
            batch[k] = batch[k].to(self.device)

        # Multi-modal specific preprocessing
        if self.is_multimodal and "img" in batch:
            try:
                self._imgsz_hw = tuple(batch["img"].shape[2:4])
            except Exception:
                self._imgsz_hw = None

            mm_c = getattr(self, "_resolved_contract", None) or _val_mm_contract(
                self.data, model=getattr(self, "model", None)
            )
            expected_channels = mm_c.fused_ch

            if batch["img"].shape[1] == expected_channels:
                pass  # 模态消融由路由层统一完成
            elif batch["img"].shape[1] == 3:
                pass  # Standard 3-channel
            else:
                LOGGER.warning(f"意外的通道数: {batch['img'].shape[1]}，期望{expected_channels}或3通道")

        return batch

    def _apply_modality_ablation(self, batch):
        """
        Apply single-modality ablation by zeroing out non-selected modality channels.
        
        Supports dynamic channel configuration based on data['Xch'].

        Args:
            batch (dict): Batch data to modify
        """
        if not self.modality:
            return

        images = batch["img"]  # [B, fused_ch, H, W]
        mm_c = getattr(self, "_resolved_contract", None) or _val_mm_contract(
            self.data, model=getattr(self, "model", None)
        )

        if images.shape[1] != mm_c.fused_ch:
            LOGGER.warning(f"Channel mismatch: expected {mm_c.fused_ch}, got {images.shape[1]}")
            return

        # 按槽位消融（Wave 4）：保留目标模态，其余槽位置零
        target_slot = None
        try:
            target_slot = mm_c.slot_of(self.modality) if self.modality not in ("RGB",) else mm_c.slots[0]
        except ValueError:
            target_slot = mm_c.slots[0]
        for slot, sl in zip(mm_c.slots, mm_c.slices):
            if slot != target_slot:
                images[:, sl, :, :] = 0
                LOGGER.debug(f"单模态{self.modality}验证: 槽位{slot}已置零")

        batch["img"] = images

    def _parse_multimodal_config(self):
        """
        Parse and validate multi-modal configuration from data.yaml.

        Uses safe data access pattern from YOLOMM to avoid AttributeError during initialization.
        Maintains consistency with RTDETRMMTrainer configuration parsing.

        Returns:
            dict: Parsed multi-modal configuration
        """
        # Safe data access - use getattr to avoid AttributeError during initialization
        data = getattr(self, 'data', None)

        # Priority 1: User-specified modality parameter (single-modal validation)
        if self.modality:
            rgb_modality, x_modality = resolve_modality_pair(data, default_secondary=self._determine_x_modality_from_data())
            resolved_modality = resolve_requested_modality_token(
                self.modality, [rgb_modality, x_modality], default_x=x_modality, strict=True
            )
            config = {
                'models': [rgb_modality, x_modality],
                'modalities': {
                    rgb_modality: get_modality_path_from_data(data, rgb_modality),
                    x_modality: self._get_x_modality_path(x_modality),
                }
            }
            LOGGER.info(
                "Single-modal validation bridge complete: requested=%s -> resolved=%s, pair=%s",
                self.modality,
                resolved_modality,
                config['models'],
            )
            return config

        # Priority 2: Dual-modal validation (use original configuration parsing logic)
        return self._get_default_multimodal_config()

    def _get_default_multimodal_config(self):
        """
        Get default multi-modal configuration from data.yaml.

        Supports N modalities: modality_used/models are passed through as-is.
        The channel truth comes from the slot contract, not from pair flattening.

        Returns:
            dict: Default multi-modal configuration.
        """
        data = getattr(self, 'data', None)

        def _build(models_list):
            return {
                'models': list(models_list),
                'modalities': {m: get_modality_path_from_data(data, m) for m in models_list},
            }

        if not data:
            LOGGER.warning("验证器未提供数据配置，使用默认多模态配置: rgb+depth")
            rgb_modality, x_modality = resolve_modality_pair(
                None, default_secondary=self._determine_x_modality_from_data()
            )
            return _build([rgb_modality, x_modality])

        # Priority 1: modality_used field (N-modal)
        if 'modality_used' in data:
            modality_used = data['modality_used']
            if isinstance(modality_used, list) and len(modality_used) >= 2:
                LOGGER.info(f"验证-从modality_used配置读取模态组合: {list(modality_used)}")
                return _build(modality_used)

        # Priority 2: models field (backward compatibility, N-modal)
        if 'models' in data:
            models = data['models']
            if isinstance(models, list) and len(models) >= 2:
                LOGGER.info(f"验证-从models配置读取模态组合: {list(models)}")
                return _build(models)

        # Fallback: infer primary + secondary from legacy fields
        rgb_modality, x_modality = resolve_modality_pair(
            data, default_secondary=self._determine_x_modality_from_data()
        )
        LOGGER.info(f"验证-生成默认多模态配置: {rgb_modality}+{x_modality}")
        return _build([rgb_modality, x_modality])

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
        # 优先从data.yaml的modality字段读取
        data = getattr(self, 'data', None)
        if data and 'modality' in data:
            modality_paths = data['modality']
            if isinstance(modality_paths, dict) and modality_name in modality_paths:
                return modality_paths[modality_name]
        
        # 向后兼容：检查modalities字段
        if data and 'modalities' in data:
            modalities = data['modalities']
            if isinstance(modalities, dict) and modality_name in modalities:
                return modalities[modality_name]
        
        return get_modality_path_from_data(data, modality_name)

    def _determine_x_modality_from_data(self):
        """
        Intelligently determine X modality type from data configuration.

        Returns:
            str: X modality identifier (e.g., 'depth', 'thermal', 'ir').
        """
        # Safe data access - use getattr to avoid AttributeError during initialization
        data = getattr(self, 'data', None)

        # Check data.yaml for modality information
        if data:
            # Check modality_used
            if 'modality_used' in data:
                modality_used = data['modality_used']
                x_modality = extract_x_modality_name_from_data(data)
                if x_modality != 'unknown':
                    LOGGER.info(f"从数据配置解析X模态: {x_modality}")
                    return x_modality

        # Use depth as default when undetermined
        LOGGER.warning("无法自动确定X模态类型，使用默认值: depth")
        return 'depth'

    def _validate_modality_compatibility(self):
        """
        Validate compatibility between user-specified modality parameter and data configuration.

        Raises:
            ValueError: When modality parameter is incompatible with available data
        """
        if not self.modality:
            return

        # Get available modalities
        available_modalities = []
        if hasattr(self, 'multimodal_config') and self.multimodal_config:
            available_modalities = self.multimodal_config.get('models', [])
        elif hasattr(self, 'data') and self.data and 'models' in self.data:
            available_modalities = self.data['models']

        # Validate modality compatibility
        if available_modalities:
            try:
                resolved = resolve_requested_modality_token(
                    self.modality, available_modalities, default_x=self._determine_x_modality_from_data(), strict=True
                )
            except ValueError as exc:
                raise ValueError(
                    f"指定的验证modality '{self.modality}' 不在可用模态列表中: {available_modalities}。"
                    f"请检查数据配置或modality参数。"
                ) from exc
            LOGGER.info(f"✅ 验证模态兼容性通过: '{self.modality}' 映射到 {resolved}")
        else:
            # If unable to get available modalities, just give a warning
            LOGGER.warning(f"⚠️  无法验证modality '{self.modality}' 的兼容性，未找到可用模态配置")

    def plot_val_samples(self, batch, ni):
        """绘制验证样本 — 薄包装，委托 MultiModalPlotter。"""
        from ultralytics.models.utils.multimodal.plotter import MultiModalPlotter
        from ultralytics.models.utils.multimodal.vis import (
            extract_precision_contract_from_batch,
            ensure_batch_idx_long,
        )

        # 契约优先取模型 router，避免 data-only 解析退回单槽
        # OBB 任务：旋转框密集 → 隐藏框上文字，改用右上角统一图例（颜色↔类名）
        _is_obb = getattr(self.args, 'task', '') == 'obb'

        plotter = MultiModalPlotter(self.save_dir, on_plot=self.on_plot)
        plotter.plot_batch(
            stage="val", source="labels", images=batch["img"],
            batch_idx=ensure_batch_idx_long(batch["batch_idx"]),
            cls=batch["cls"].squeeze(-1), bboxes=batch["bboxes"],
            obb=batch.get("obb"),
            contract=getattr(self, "_resolved_contract", None) or _val_mm_contract(
                getattr(self, 'data', None), model=getattr(self, "model", None)
            ),
            data=getattr(self, 'data', None),
            precision_contract=extract_precision_contract_from_batch(batch),
            paths=batch["im_file"], names=self.names, batch_ni=ni,
            show_box_labels=not _is_obb, legend=_is_obb,
        )
    
    def plot_predictions(self, batch, preds, ni):
        """绘制预测结果 — 薄包装，坐标转换在入口完成后委托 MultiModalPlotter。

        OBB 任务绕过通用 output_to_target（其只取前 6 列会把角度 r 误当 conf），
        直接从 pred dict 抽取 xywhr [N,5] 并保留角度，再归一化前 4 列。
        """
        from ultralytics.models.utils.multimodal.plotter import MultiModalPlotter
        from ultralytics.models.utils.multimodal.vis import (
            extract_precision_contract_from_batch,
            to_norm_xywh_for_plot,
            ensure_batch_idx_long,
            clip_boxes_norm_xywh,
        )

        multimodal_images = batch["img"]
        # 契约优先取模型 router，避免 data-only 解析退回单槽
        _, _, H, W = multimodal_images.shape
        _is_obb = getattr(self.args, 'task', '') == 'obb'

        if _is_obb:
            # OBB: 直接从 pred dict/tensor 抽取 xywhr [N,5]（含角度），保留 5 列
            # output_to_target 对 [cx,cy,w,h,r,conf,cls] 只取前 6 列会把 r 当 conf，故绕过
            batch_ids_list, cls_list, boxes_list, confs_list = [], [], [], []
            for bi, p in enumerate(preds):
                if p is None:
                    continue
                if isinstance(p, dict):
                    bboxes = p.get("bboxes")
                    cls_t = p.get("cls")
                    conf_t = p.get("conf")
                else:
                    if p.shape[-1] < 7:
                        continue
                    bboxes = p[:, :5]
                    conf_t = p[:, 5]
                    cls_t = p[:, 6]
                if bboxes is None or bboxes.shape[0] == 0:
                    continue
                n = bboxes.shape[0]
                batch_ids_list.append(torch.full((n,), bi, dtype=torch.long))
                cls_list.append(cls_t)
                boxes_list.append(bboxes)
                confs_list.append(conf_t)

            if batch_ids_list:
                batch_ids_norm = ensure_batch_idx_long(torch.cat(batch_ids_list, dim=0))
                cls_ids_norm = torch.cat(cls_list, dim=0).long()
                boxes_norm = torch.cat(boxes_list, dim=0).float()
                confs_norm = torch.cat(confs_list, dim=0).float()
                # 仅归一化 x,y,w,h（前 4 列），角度 r 不变
                boxes_norm[:, 0] /= W
                boxes_norm[:, 1] /= H
                boxes_norm[:, 2] /= W
                boxes_norm[:, 3] /= H
            else:
                batch_ids_norm = ensure_batch_idx_long(torch.zeros((0,), dtype=torch.long))
                cls_ids_norm = torch.zeros((0,), dtype=torch.long)
                boxes_norm = torch.zeros((0, 5), dtype=torch.float32)
                confs_norm = torch.zeros((0,), dtype=torch.float32)
        else:
            # 通用检测：output_to_target → 像素 xywh → 归一化 xywh
            from ultralytics.utils.plotting import output_to_target

            batch_ids, cls_ids, boxes_xywh_px, confs = output_to_target(preds, max_det=self.args.max_det)
            batch_ids_norm, cls_ids_norm, boxes_norm, confs_norm = to_norm_xywh_for_plot(
                batch_ids, cls_ids, boxes_xywh_px, confs, (H, W)
            )
            batch_ids_norm = ensure_batch_idx_long(batch_ids_norm)
            if (isinstance(boxes_norm, torch.Tensor) and boxes_norm.numel() > 0) or (
                isinstance(boxes_norm, np.ndarray) and boxes_norm.size > 0
            ):
                boxes_norm = clip_boxes_norm_xywh(boxes_norm, 0.0, 1.0, 0.0, 1.0)

        plotter = MultiModalPlotter(self.save_dir, on_plot=self.on_plot)
        plotter.plot_batch(
            stage="val", source="pred", images=multimodal_images,
            batch_idx=batch_ids_norm, cls=cls_ids_norm, bboxes=boxes_norm, confs=confs_norm,
            obb=boxes_norm if _is_obb else None,
            contract=getattr(self, "_resolved_contract", None) or _val_mm_contract(
                getattr(self, 'data', None), model=getattr(self, "model", None)
            ),
            data=getattr(self, 'data', None),
            precision_contract=extract_precision_contract_from_batch(batch),
            paths=batch["im_file"], names=self.names, batch_ni=ni,
            show_box_labels=not _is_obb, legend=_is_obb,
        )

    # ------------------------------------------------------------------
    # AFSS per-sample scoring helpers
    # ------------------------------------------------------------------

    def afss_score_sample(self, pred, batch, si):
        """Build one AFSS score row for detect task from validator-native primitives."""
        if "im_file" not in batch:
            raise KeyError("AFSS sample scoring requires batch['im_file']")
        pbatch = self._prepare_batch(si, batch)
        predn = self._prepare_pred(pred, pbatch)
        result = self._process_batch(predn, pbatch)
        tp = result["tp"]
        matched = int(tp[:, 0].sum()) if len(tp) else 0
        return build_detect_afss_score_row(
            im_file=str(batch["im_file"][si]),
            matched=matched,
            pred_count=int(len(predn["cls"])),
            gt_count=int(len(pbatch["cls"])),
            task_name="detect",
        )

    def afss_score_batch(self, preds, batch):
        """Score all samples in a batch for AFSS detect adapter reuse."""
        return [self.afss_score_sample(pred, batch, si) for si, pred in enumerate(preds)]

    def score_sample(self, pred, batch, si):
        """Backward-compatible AFSS sample helper for legacy scorer calls."""
        return self.afss_score_sample(pred, batch, si)

    def score_batch(self, preds, batch):
        """Backward-compatible AFSS batch helper for legacy scorer calls."""
        return self.afss_score_batch(preds, batch)
