# Ultralytics YOLO 🚀, AGPL-3.0 license

import numpy as np
from pathlib import Path
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.data.dataset import YOLOMultiModalImageDataset
from ultralytics.data import build_yolo_dataset
from ultralytics.data.multimodal.precision_contract import (


    apply_dataset_precision_contract,
    extract_batch_precision_contract,
)
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.torch_utils import de_parallel
import torch
from ultralytics.utils.checks import check_imgsz
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils import TQDM, callbacks, emojis
from ultralytics.utils.ops import Profile
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import (
    maybe_log_multimodal_canonical_summary,
    select_device,
    set_multimodal_complexity_owner_state,
    smart_inference_mode,
)
import json
from ultralytics.nn.mm.utils import (
    get_modality_path_from_data,
    get_runtime_x_modality_name,
    normalize_modality_token,
    resolve_requested_modality_token,
    resolve_modality_pair,
    extract_x_modality_name_from_data,
)
from ultralytics.engine.afss.tasks.detect import build_detect_afss_score_row

def _val_mm_contract(data):
    """val/predict 侧取契约：按 data 配置键控缓存（跨数据集不会串味）。"""
    from ultralytics.nn.mm.utils import resolve_multimodal_channel_contract_cached
    return resolve_multimodal_channel_contract_cached(data=data)



class MultiModalDetectionValidator(DetectionValidator):
    _tid = "62306802"
    """
    多模态检测验证器，处理RGB+X输入的验证和评估。
    
    这个类继承DetectionValidator，重写关键方法以支持多模态数据集和动态通道输入。
    与MultiModalDetectionTrainer保持一致的多模态数据处理能力。
    """

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        """
        初始化多模态检测验证器。

        Args:
            dataloader: 数据加载器
            save_dir: 保存目录
            pbar: 进度条（当前项目不支持，忽略）
            args: 参数配置
            _callbacks: 回调函数
        """
        # 适配当前项目的DetectionValidator.__init__签名（不包含pbar参数）
        super().__init__(dataloader, save_dir, args, _callbacks)
        
        # Get modality parameter from standard cfg system (与训练器保持一致)
        # Modality validation is handled by cfg system, no local validation needed
        # Handle both dict and object-like args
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
        
        # Initialize modality-specific attributes
        self.is_dual_modal = self.modality is None
        self.is_modality_ablation = self.modality is not None
        self.is_single_modal = self.is_modality_ablation
        
        # # 日志输出
        # if self.modality:
        #     LOGGER.info(f"初始化MultiModalDetectionValidator - 单模态验证模式: {self.modality}-only")
        # else:
        #     LOGGER.info("初始化MultiModalDetectionValidator - 双模态验证模式")
        
        # 初始化多模态配置（稍后在有data属性时解析）
        self.multimodal_config = None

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

    @smart_inference_mode()
    def __call__(self, trainer=None, model=None):
        """
        执行验证过程，支持6通道多模态输入。
        
        重写基类方法以支持6通道warmup和多模态数据处理。
        """
        self.training = trainer is not None
        augment = self.args.augment and (not self.training)
        if self.training:
            self.device = trainer.device
            # 关键修复：保护多模态验证器的data配置不被覆盖
            # 只有当验证器没有data配置时才从trainer获取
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
            # 将runtime模态参数注入router（训练态）
            if hasattr(model, 'mm_router') and model.mm_router and self.modality:
                model.mm_router.set_runtime_params(
                    self.modality,
                    strategy=getattr(self.args, 'ablation_strategy', None),
                    seed=getattr(self.args, 'seed', None),
                )
        else:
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
                self.args.batch = model.metadata.get("batch", 1)  # export.py models default to batch-size 1
                LOGGER.info(f"Setting batch={self.args.batch} input of shape ({self.args.batch}, 6, {imgsz}, {imgsz})")

            if str(self.args.data).split(".")[-1] in {"yaml", "yml"}:
                self.data = check_det_dataset(self.args.data)
            else:
                raise FileNotFoundError(emojis(f"Dataset '{self.args.data}' for task={self.args.task} not found ❌"))

            if self.device.type in {"cpu", "mps"}:
                self.args.workers = 0  # faster CPU val as time dominated by inference, not dataloading
            if not pt:
                self.args.rect = False
            self.stride = model.stride  # used in get_dataloader() for padding
            _split_path = self.data.get(self.args.split)
            if _split_path is None:
                raise ValueError(
                    f"val: data.yaml 不含 split '{self.args.split}'（现有字段: train={self.data.get('train')!r}, "
                    f"val={self.data.get('val')!r}, test={self.data.get('test')!r}）。"
                    f"请在 data.yaml 添加该 split 或改用 --split val。"
                )
            self.dataloader = self.dataloader or self.get_dataloader(_split_path, self.args.batch)

            model.eval()
            # 将runtime模态参数注入router（仅在PyTorch后端可用）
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
            mm_c = _val_mm_contract(self.data)
            total_channels = mm_c.fused_ch
            LOGGER.info(f"执行{total_channels}通道多模态YOLO模型warmup ({'+'.join(mm_c.modality_names)})")
            model.warmup(imgsz=(1 if pt else self.args.batch, total_channels, imgsz, imgsz))

            set_multimodal_complexity_owner_state(model, direct_ingress=True)
            maybe_log_multimodal_canonical_summary(model, imgsz=imgsz, logger=LOGGER, direct_ingress=True)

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
                    # 验证阶段只累计标准检测损失项，显式屏蔽 distill_* 训练监督项。
                    orig_mode = model.training
                    try:
                        model.train()
                        loss_items = model.loss(batch, preds)[1]
                        if loss_items.numel() != len(self._val_loss_names):
                            raise RuntimeError(
                                f"Validation loss dimension mismatch: got {loss_items.numel()} items from model.loss(), "
                                f"but validator expects {len(self._val_loss_names)} non-distill items {self._val_loss_names}."
                            )
                        self.loss += loss_items
                    finally:
                        if not orig_mode:
                            model.eval()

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
        self.speed = dict(zip(self.speed.keys(), (x.t / len(self.dataloader.dataset) * 1e3 for x in dt)))
        self.finalize_metrics()
        self.print_results()
        self.run_callbacks("on_val_end")
        if self.training:
            model.float()
            results = {**stats, **self._label_val_loss_items(self.loss.cpu() / len(self.dataloader), prefix="val")}
            return {k: round(float(v), 5) for k, v in results.items()}  # return results as 5 decimal place floats
        else:
            LOGGER.info(
                "Speed: {:.1f}ms preprocess, {:.1f}ms inference, {:.1f}ms loss, {:.1f}ms postprocess per image".format(
                    *tuple(self.speed.values())
                )
            )
            if self.args.save_json and self.jdict:
                with open(str(self.save_dir / "predictions.json"), "w") as f:
                    LOGGER.info(f"Saving {f.name}...")
                    json.dump(self.jdict, f)  # flatten and save
                stats = self.eval_json(stats)  # update stats
            if self.args.save_csv:
                from ultralytics.utils.val_results import save_validation_csv

                save_validation_csv(self.metrics.results_dict, self.metrics, self.save_dir, "detect", self.names)
            if self.args.plots or self.args.save_json:
                LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}")
            return stats

    def _parse_multimodal_config(self):
        """
        解析和验证数据配置文件中的多模态设置。
        
        与MultiModalDetectionTrainer使用相同的配置解析逻辑，
        确保训练和验证阶段使用一致的多模态配置。
        
        优先支持用户指定的单模态验证参数。
        
        Returns:
            dict: 解析后的多模态配置
        """
        # 优先检查用户指定的modality参数（单模态验证）
        if self.modality:
            primary_modality, secondary_modality = resolve_modality_pair(self.data, default_secondary=self._determine_x_modality_from_data())
            resolved_modality = resolve_requested_modality_token(
                self.modality, [primary_modality, secondary_modality], default_x=secondary_modality, strict=True
            )
            config = {
                'models': [primary_modality, secondary_modality],
                'modalities': {
                    primary_modality: get_modality_path_from_data(self.data, primary_modality),
                    secondary_modality: self._get_x_modality_path(secondary_modality)
                }
            }
            LOGGER.info(
                "单模态验证桥接完成: requested=%s -> resolved=%s, pair=%s",
                self.modality,
                resolved_modality,
                config['models'],
            )
            return config
        
        # 双模态验证：单一委托 _get_default_multimodal_config 作为唯一真相源
        return self._get_default_multimodal_config()
    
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
        智能确定X模态类型，避免硬编码depth。（与训练器完全一致）

        优先级:
        1. 从共享解析组件读取已配置的真实X模态
        2. 从数据目录结构推断
        3. 最后使用depth作为默认值

        Returns:
            str: X模态类型标识符
        """
        x_modality = extract_x_modality_name_from_data(self.data)
        if x_modality != 'unknown':
            LOGGER.info(f"验证-从数据配置解析X模态: {x_modality}")
            return x_modality

        if self.data and 'path' in self.data:
            try:
                import os
                data_path = self.data['path']
                if os.path.exists(data_path):
                    for item in os.listdir(data_path):
                        if item.startswith('images_') and item != 'images':
                            x_modality = item.replace('images_', '')
                            LOGGER.info(f"验证-从目录结构推断X模态: {x_modality}")
                            return x_modality
            except Exception as e:
                LOGGER.debug(f"验证-目录结构推断失败: {e}")

        LOGGER.warning("验证-无法自动确定X模态类型，使用默认值: depth")
        return 'depth'

    def _get_default_multimodal_config(self):
        """
        获取默认的多模态验证配置，优先从数据配置文件读取。（与训练器保持一致）

        字段优先级：modality_used（新默认）→ models（旧兼容）→ 推断 fallback。
        路径映射统一通过 get_modality_path_from_data 解析，自动支持
        modality/modalities dict 字段并触发旧字段弃用提示。

        Returns:
            dict: 默认多模态配置
        """
        def _build(models_list):
            return {
                'models': list(models_list),
                'modalities': {
                    m: get_modality_path_from_data(self.data, m) for m in models_list
                }
            }

        # 无数据配置：返回推断默认
        if not self.data:
            LOGGER.warning("验证器未提供数据配置，使用默认多模态配置: rgb+depth")
            rgb_modality, x_modality = resolve_modality_pair(
                None, default_secondary=self._determine_x_modality_from_data()
            )
            return _build([rgb_modality, x_modality])

        # 优先级 1：modality_used（新默认字段，N 模态契约驱动）
        if 'modality_used' in self.data:
            modality_used = self.data['modality_used']
            if isinstance(modality_used, list) and len(modality_used) >= 2:
                LOGGER.info(f"验证-从modality_used配置读取模态组合: {list(modality_used)}")
                return _build(modality_used)

        # 优先级 2：models（旧字段兼容）
        if 'models' in self.data:
            models = self.data['models']
            if isinstance(models, list) and len(models) >= 2:
                LOGGER.info(f"验证-从models配置读取模态组合: {list(models)}")
                return _build(models)

        # 优先级 3：推断 fallback
        rgb_modality, x_modality = resolve_modality_pair(
            self.data, default_secondary=self._determine_x_modality_from_data()
        )
        LOGGER.info(f"验证-生成默认多模态配置: {rgb_modality}+{x_modality}")
        return _build([rgb_modality, x_modality])

    def get_desc(self):
        """返回带 F1 列的多模态验证表头（在 P/R 之后插入 F1）。"""
        return ("%22s" + "%11s" * 7) % ("Class", "Images", "Instances", "Box(P", "R", "F1", "mAP50", "mAP50-95)")

    def print_results(self):
        """输出带 F1 列的多模态验证结果。"""
        pf = "%22s" + "%11i" * 2 + "%11.3g" * 5  # P, R, F1, mAP50, mAP50-95

        # mean F1
        f1_arr = self.metrics.box.f1
        mf = float(f1_arr.mean()) if hasattr(f1_arr, 'mean') and len(f1_arr) else 0.0

        # mean results: [mp, mr, map50, map]
        mr = self.metrics.mean_results()
        LOGGER.info(
            pf % ("all", self.seen, self.metrics.nt_per_class.sum(), mr[0], mr[1], mf, mr[2], mr[3])
        )

        if self.metrics.nt_per_class.sum() == 0:
            LOGGER.warning(f"no labels found in {self.args.task} set, can not compute metrics without labels")

        # per-class
        if self.args.verbose and not self.training and self.nc > 1 and len(self.metrics.stats):
            for i, c in enumerate(self.metrics.ap_class_index):
                p, r, ap50, ap = self.metrics.box.class_result(i)
                f1_i = float(self.metrics.box.f1[i]) if i < len(self.metrics.box.f1) else 0.0
                LOGGER.info(
                    pf
                    % (
                        self.names[c],
                        self.metrics.nt_per_image[c],
                        self.metrics.nt_per_class[c],
                        p, r, f1_i, ap50, ap,
                    )
                )

    def build_dataset(self, img_path, mode="val", batch=None):
        """
        构建多模态验证数据集。
        
        重写父类方法，通过传递multi_modal_image=True参数启用YOLOMultiModalImageDataset，
        确保验证阶段也能正确处理多模态数据，与训练器保持一致。
        
        Args:
            img_path (str): 图像路径
            mode (str): 模式（val/test）
            batch (int, optional): 批次大小
            
        Returns:
            YOLOMultiModalImageDataset: 多模态验证数据集对象
        """
        # 延迟解析多模态配置（确保data属性已设置）
        if self.multimodal_config is None:
            self.multimodal_config = self._parse_multimodal_config()
            LOGGER.info(f"多模态验证配置解析完成 - 模态: {self.multimodal_config['models']}")
        
        # 使用解析后的模态配置（N 模态，不做 pair 压扁）
        modalities = self.multimodal_config['models']
        modalities_dict = self.multimodal_config['modalities']

        # deprecated：仅 N==2 时提供 x_modality 显示值（Wave 5 删除）
        x_modality = modalities[1] if len(modalities) == 2 else "+".join(modalities[1:])
        x_modality_dir = modalities_dict.get(modalities[1]) if len(modalities) >= 2 else None

        # 获取stride参数（确保已设置）
        stride = self.stride if hasattr(self, 'stride') and self.stride else 32

        # 优化日志输出，区分单模态和双模态验证，与训练器保持一致的格式
        if self.modality:
            # 单模态验证日志 - 与训练器格式保持一致
            LOGGER.info(f"构建多模态验证数据集 - 模式: {mode}, 路径: {img_path}, 模态: {modalities}")
            LOGGER.info(f"启用单模态验证: {self.modality}-only，将应用智能模态填充")
        else:
            # 双模态验证日志 - 与训练器格式保持一致
            LOGGER.info(f"构建多模态验证数据集 - 模式: {mode}, 路径: {img_path}, 模态: {modalities}")

        # 调用build_yolo_dataset，传递multi_modal_image=True启用多模态数据集
        return build_yolo_dataset(
            self.args, img_path, batch, self.data,
            mode=mode,
            rect=True,  # 验证模式默认使用矩形推理
            stride=stride,
            multi_modal_image=True,  # 关键参数：启用YOLOMultiModalImageDataset
            x_modality=x_modality,  # 传递X模态类型
            x_modality_dir=x_modality_dir,  # 传递X模态目录路径
            modalities=modalities,  # 传递模态配置（向后兼容）
            precision_report_dir=self.save_dir,
            # 移除train_modality参数传递，改为在验证器中实现模态消融逻辑
        )

    def init_metrics(self, model):
        """
        初始化评估指标。
        
        多模态验证使用标准YOLO评估指标：
        - mAP@0.5
        - mAP@0.5:0.95
        - Precision
        - Recall
        
        保持与DetectionValidator完全一致的评估体系。
        """
        super().init_metrics(model)
        self.x_modality_name = get_runtime_x_modality_name(model)
        
        # 确保stride属性被正确设置
        if model and not hasattr(self, 'stride'):
            self.stride = max(int(de_parallel(model).stride.max() if hasattr(model, 'stride') else 0), 32)
        
        # LOGGER.info("初始化多模态评估指标 - 使用标准YOLO指标")
        
    def preprocess(self, batch):
        """多模态感知的预处理。

        与 MultiModalDetectionTrainer.preprocess_batch 保持一致的归一化策略。
        Legacy+legacy 恢复 29e006c^ 语义; mixed 按 per-modality 处理。
        """
        batch["img"] = batch["img"].to(self.device, non_blocking=True)
        raw_dtype = batch["img"].dtype
        img = batch["img"].float()
        # contract-driven：训练/验证共享 dataset-run precision contract
        img = apply_dataset_precision_contract(img, extract_batch_precision_contract(batch), raw_dtype=raw_dtype)
        batch["img"] = img

        if self.args.half:
            from ultralytics.nn.mm.utils import check_tensor_dtype_for_half
            check_tensor_dtype_for_half(batch["img"], context="MultiModal validation preprocess")
            batch["img"] = batch["img"].half()

        # 可选：与训练一致拼接 availability mask（默认关闭，保持既有评估口径）
        if bool(getattr(self.args, "mm_val_mask", False)):
            batch["img"] = self._concat_avail_mask(batch["img"], batch)

        for k in ("batch_idx", "cls", "bboxes"):
            batch[k] = batch[k].to(self.device)

        # 支持动态通道数验证
        xch = _val_mm_contract(self.data).secondary_ch  # deprecated; fused = _val_mm_contract(self.data).fused_ch
        expected_channels = _val_mm_contract(self.data).fused_ch
        if batch["img"].shape[1] != expected_channels:
            LOGGER.warning(f"期望{expected_channels}通道输入（RGB:3 + X:{xch}），但收到 {batch['img'].shape[1]} 通道")

        return batch

    def _concat_avail_mask(self, img, batch):
        """[B,fused,H,W] + [B,M,H,W] → [B,input_ch,H,W]；与训练侧 _concat_mask 语义一致。"""
        contract = _val_mm_contract(self.data)
        avail = batch.get("mm_avail")
        if avail is None or contract.mask_channels <= 0:
            return img
        if img.shape[1] != contract.fused_ch:
            return img  # 已是 input_ch 或非标准布局，不重复拼接
        if not torch.is_tensor(avail):
            avail = torch.as_tensor(np.asarray(avail), dtype=torch.float32)
        mask = avail.to(img.device, img.dtype)[:, :, None, None].expand(-1, -1, *img.shape[2:])
        return torch.cat([img, mask], dim=1)

    def _apply_modality_ablation(self, batch):
        """
        应用模态消融逻辑，通过将非选定模态的通道置零来实现单模态验证。
        
        通道映射：[RGB(0:3), X(3:3+Xch)]
        
        Args:
            batch (dict): 包含图像数据的批次
        """
        if not self.modality:
            return
        
        images = batch["img"]  # Shape: [B, fused_ch, H, W]
        mm_c = _val_mm_contract(self.data)

        # 按槽位消融（Wave 4）：保留目标模态，其余槽位置零
        try:
            target_slot = mm_c.slots[0] if self.modality == "RGB" else mm_c.slot_of(self.modality)
        except ValueError:
            target_slot = mm_c.slots[0]
        for slot, sl in zip(mm_c.slots, mm_c.slices):
            if slot != target_slot:
                images[:, sl, :, :] = 0
                LOGGER.debug(f"单模态{self.modality}验证: 槽位{slot}已置零")

        batch["img"] = images
        
    def plot_val_samples(self, batch, ni):
        """
        绘制验证样本 — 改为薄包装，全部委托 MultiModalPlotter。

        支持：
        - 双模态：输出 RGB、X 与并排对比图
        - 单模态（modality="RGB"）：仅输出 RGB
        - 单模态（modality="X" / 具体模态名）：仅输出 X
        """
        from ultralytics.models.utils.multimodal.plotter import MultiModalPlotter
        from ultralytics.models.utils.multimodal.vis import (
            extract_precision_contract_from_batch,
            ensure_batch_idx_long,
        )

        plotter = MultiModalPlotter(self.save_dir, on_plot=self.on_plot)
        plotter.plot_batch(
            stage="val", source="labels", images=batch["img"],
            batch_idx=ensure_batch_idx_long(batch["batch_idx"]),
            cls=batch["cls"].squeeze(-1), bboxes=batch["bboxes"],
            contract=_val_mm_contract(self.data),
            data=getattr(self, 'data', None),
            precision_contract=extract_precision_contract_from_batch(batch),
            paths=batch["im_file"], names=self.names, batch_ni=ni,
        )
        
    def plot_predictions(self, batch, preds, ni):
        """
        绘制预测结果 — 改为薄包装，坐标转换在入口完成后委托 MultiModalPlotter。

        统一坐标制：output_to_target → 像素 xywh → 归一化 xywh → 绘图。
        """
        from ultralytics.utils.plotting import output_to_target
        from ultralytics.models.utils.multimodal.plotter import MultiModalPlotter
        from ultralytics.models.utils.multimodal.vis import (
            extract_precision_contract_from_batch,
            to_norm_xywh_for_plot,
            ensure_batch_idx_long,
            clip_boxes_norm_xywh,
        )

        # 多模态张量与 X 通道数
        multimodal_images = batch["img"]

        # 统一坐标制：output_to_target → 像素 xywh → 归一化 xywh
        batch_ids, cls_ids, boxes_xywh_px, confs = output_to_target(preds, max_det=self.args.max_det)
        _, _, H, W = multimodal_images.shape
        batch_ids_norm, cls_ids_norm, boxes_norm, confs_norm = to_norm_xywh_for_plot(
            batch_ids, cls_ids, boxes_xywh_px, confs, (H, W)
        )
        batch_ids_norm = ensure_batch_idx_long(batch_ids_norm)
        # 几何裁剪到单图域 [0,1]，防越界
        if (isinstance(boxes_norm, torch.Tensor) and boxes_norm.numel() > 0) or (
            isinstance(boxes_norm, np.ndarray) and boxes_norm.size > 0
        ):
            boxes_norm = clip_boxes_norm_xywh(boxes_norm, 0.0, 1.0, 0.0, 1.0)

        plotter = MultiModalPlotter(self.save_dir, on_plot=self.on_plot)
        plotter.plot_batch(
            stage="val", source="pred", images=multimodal_images,
            batch_idx=batch_ids_norm, cls=cls_ids_norm, bboxes=boxes_norm, confs=confs_norm,
            contract=_val_mm_contract(getattr(self, 'data', None)),
            data=getattr(self, 'data', None),
            precision_contract=extract_precision_contract_from_batch(batch),
            paths=batch["im_file"], names=self.names, batch_ni=ni,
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

 
