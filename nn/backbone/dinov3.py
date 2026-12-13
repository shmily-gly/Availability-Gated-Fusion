"""DINOv3 骨干接入（纯 torch 实现，不依赖 timm / Meta 官方仓库）。

结构、键名与 Meta 官方 `facebookresearch/dinov3` 的 `DinoVisionTransformer` 1:1 对齐，
因此可直接 ``load_state_dict`` 官方发布的 ``dinov3_vits16_pretrain_lvd1689m-*.pth`` 等权重。

对外形态遵循本项目「单模块多输出主干」契约（与 ``TimmBackbone`` 相同）：
- 必须出现在 YAML 的第 0 层；
- ``self.channel`` 为 list[int]；``self.backbone = True``；
- ``forward`` 返回 ``[None, P2, P3, P4, P5]``（P2 占位为 None），对齐 0-P1/2 … 4-P5/32 五路约定。

DINOv3 是纯 ViT，patch=16 时所有 block 输出都是 stride-16，所以这里显式做了多尺度金字塔：
P3 = PixelShuffle×2(lateral0)  P4 = lateral1  P5 = Conv s2(lateral2)。

冻结属于训练超参而非模块职责：需要冻结 ViT 时在 ``model.train(freeze=["0.vit"])`` 中指定。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils import LOGGER

from ..modules.conv import Conv

# 官方 hub/backbones.py 中各变体的结构超参（全部 patch=16，rope base=100，4 个 storage token，mask_k_bias）
DINOV3_VARIANTS = {
    "vits16": dict(embed_dim=384, depth=12, num_heads=6, ffn_ratio=4, ffn="mlp"),
    "vits16plus": dict(embed_dim=384, depth=12, num_heads=6, ffn_ratio=6, ffn="swiglu"),
    "vitb16": dict(embed_dim=768, depth=12, num_heads=12, ffn_ratio=4, ffn="mlp"),
    "vitl16": dict(embed_dim=1024, depth=24, num_heads=16, ffn_ratio=4, ffn="mlp"),
    "vith16plus": dict(embed_dim=1280, depth=32, num_heads=20, ffn_ratio=6, ffn="swiglu"),
}
# 官方 checkpoint 文件名前缀 -> 变体名，便于直接传文件路径当 variant
DINOV3_FILE_PREFIXES = {
    "dinov3_vits16_": "vits16",
    "dinov3_vits16plus_": "vits16plus",
    "dinov3_vitb16_": "vitb16",
    "dinov3_vitl16_": "vitl16",
    "dinov3_vith16plus_": "vith16plus",
}
N_STORAGE_TOKENS = 4
PATCH_SIZE = 16
ROPE_BASE = 100.0


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class RopePositionEmbedding(nn.Module):
    """轴向 RoPE（官方 RopePositionEmbedding 的推理版本：normalize_coords="separate"，无坐标增广）。"""

    def __init__(self, embed_dim: int, num_heads: int, base: float = ROPE_BASE) -> None:
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0, "RoPE 要求 embed_dim 能被 4*num_heads 整除"
        self.num_heads = num_heads
        self.d_head = embed_dim // num_heads
        periods = base ** (2 * torch.arange(self.d_head // 4, dtype=torch.float32) / (self.d_head // 2))
        self.register_buffer("periods", periods, persistent=True)

    def forward(self, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
        dd = {"device": self.periods.device, "dtype": self.periods.dtype}
        coords_h = torch.arange(0.5, h, **dd) / h
        coords_w = torch.arange(0.5, w, **dd) / w
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
        coords = 2.0 * coords - 1.0
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).tile(2)  # [HW, d_head]
        return torch.sin(angles), torch.cos(angles)

    @staticmethod
    def apply(q: torch.Tensor, k: torch.Tensor, sincos: tuple[torch.Tensor, torch.Tensor]):
        """q/k: [B, heads, N, d_head]；只旋转 patch 段（前面 cls+storage 不动）。"""
        sin, cos = sincos
        prefix = q.shape[-2] - sin.shape[-2]
        assert prefix >= 0, "RoPE 前缀长度为负：token 数少于 patch 数"
        if prefix == 0:
            q_s, k_s = q, k
        else:
            q_s, k_s = q[:, :, prefix:], k[:, :, prefix:]
        sin, cos = sin.to(q.dtype), cos.to(q.dtype)
        q_s = q_s * cos + _rope_rotate_half(q_s) * sin
        k_s = k_s * cos + _rope_rotate_half(k_s) * sin
        if prefix == 0:
            return q_s, k_s
        return torch.cat([q[:, :, :prefix], q_s], dim=-2), torch.cat([k[:, :, :prefix], k_s], dim=-2)


class LinearKMaskedBias(nn.Linear):
    """官方 LinearKMaskedBias：``bias_mask`` 从 checkpoint 加载，前向时 bias * bias_mask（k 段 bias 被掩掉）。"""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=True)
        self.register_buffer("bias_mask", torch.ones(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))


class SelfAttention(nn.Module):
    """官方 SelfAttention：qkv（带 bias_mask）+ RoPE + SDPA + proj。"""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = LinearKMaskedBias(dim, dim * 3)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, sincos: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        q, k = RopePositionEmbedding.apply(q, k, sincos)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SwiGLUFFN(nn.Module):
    """官方 SwiGLUFFN（vits16plus / vith16plus）：hidden = int(hidden*2/3)，再对齐到 128。"""

    def __init__(self, dim: int, hidden: int, align_to: int = 128) -> None:
        super().__init__()
        d = int(hidden * 2 / 3)
        h = d + (-d % align_to)
        self.w1 = nn.Linear(dim, h)
        self.w2 = nn.Linear(dim, h)
        self.w3 = nn.Linear(h, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class LayerScale(nn.Module):
    """官方 layers/layer_scale.py：可学习逐通道缩放，参数名 ``gamma``。"""

    def __init__(self, dim: int, init_values: float = 1.0e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    """pre-norm + LayerScale，键名与官方 SelfAttentionBlock 一致。"""

    def __init__(self, dim: int, num_heads: int, ffn_ratio: float, ffn: str, ls_init: float = 1.0e-5) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, num_heads)
        self.ls1 = LayerScale(dim, ls_init)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * ffn_ratio)
        self.mlp = Mlp(dim, hidden) if ffn == "mlp" else SwiGLUFFN(dim, hidden)
        self.ls2 = LayerScale(dim, ls_init)

    def forward(self, x: torch.Tensor, sincos: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), sincos))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DINOv3ViT(nn.Module):
    """官方 DinoVisionTransformer 的推理子集：patch_embed + cls/storage tokens + RoPE blocks + final norm。"""

    def __init__(self, variant: str = "vits16") -> None:
        super().__init__()
        variant = str(variant)
        for prefix, name in DINOV3_FILE_PREFIXES.items():
            if Path(variant).name.startswith(prefix):
                variant = name
                break
        if variant not in DINOV3_VARIANTS:
            raise ValueError(f"DINOv3ViT: 未知 variant={variant!r}，可选 {sorted(DINOV3_VARIANTS)}")
        cfg = DINOV3_VARIANTS[variant]
        self.variant = variant
        self.embed_dim = cfg["embed_dim"]
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, self.embed_dim, PATCH_SIZE, PATCH_SIZE)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, N_STORAGE_TOKENS, self.embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, self.embed_dim))
        self.rope_embed = RopePositionEmbedding(self.embed_dim, cfg["num_heads"])
        self.blocks = nn.ModuleList(
            Block(self.embed_dim, cfg["num_heads"], cfg["ffn_ratio"], cfg["ffn"]) for _ in range(cfg["depth"])
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)

    def forward_features(self, x: torch.Tensor, tap_layers: Sequence[int]) -> list[torch.Tensor]:
        """返回 tap_layers 各 block 输出（已过最终 norm，去掉 cls/storage），形状 [B, C, h, w]。"""
        x = self.patch_embed.proj(x)  # [B, C, h, w]
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, hw, C]
        x = torch.cat([self.cls_token.expand(b, -1, -1), self.storage_tokens.expand(b, -1, -1), x], dim=1)
        sincos = self.rope_embed(h, w)
        take = set(int(i) for i in tap_layers)
        if not take or min(take) < 0 or max(take) >= len(self.blocks):
            raise ValueError(f"DINOv3ViT: tap_layers={list(tap_layers)} 越界，depth={len(self.blocks)}")
        outs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, sincos)
            if i in take:
                out = self.norm(x)[:, 1 + N_STORAGE_TOKENS :]
                outs.append(out.transpose(1, 2).reshape(b, c, h, w))
        return outs


def _unwrap_state_dict(ckpt) -> dict:
    for key in ("state_dict", "model", "teacher", "module"):
        if isinstance(ckpt, dict) and key in ckpt and isinstance(ckpt[key], dict):
            ckpt = ckpt[key]
    sd = {}
    for k, v in ckpt.items():
        for prefix in ("module.", "_orig_mod.", "backbone."):
            if k.startswith(prefix):
                k = k[len(prefix) :]
        sd[k] = v
    return sd


class DINOv3Backbone(nn.Module):
    """多模态入口投影 + DINOv3 ViT + 多尺度金字塔，单模块多输出主干。

    Args:
        in_chans: 由 ``parse_model`` 注入（RGB=3 / Dual=6 …）。
        variant: ``vits16`` / ``vits16plus`` / ``vitb16`` / ``vitl16`` / ``vith16plus``。
        weights: 官方 ``.pth`` 本地路径；空串表示随机初始化。
        out_ch: 各路输出通道。
        tap_layers: 取哪 3 个 block；默认按 depth 均匀取。

    冻结策略不在模块里做：需要冻结 ViT 主体时，在 ``train()`` 传 ``freeze=["0.vit"]``
    （训练器按 ``model.<x>.`` 前缀匹配参数名，``input_proj / lateral / p5_down`` 仍可训练）。
    ViT 内部没有 Dropout / DropPath / BN，train 与 eval 模式行为一致，无需额外处理。
    """

    def __init__(
        self,
        in_chans: int,
        variant: str = "vits16",
        weights: str = "",
        out_ch: int = 256,
        tap_layers: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.in_chans = int(in_chans)
        self.out_ch = int(out_ch)
        if self.in_chans <= 0 or self.out_ch <= 0:
            raise ValueError(f"DINOv3Backbone: in_chans/out_ch 必须为正整数，当前 {self.in_chans}/{self.out_ch}")

        self.input_proj = Conv(self.in_chans, 3, k=1, s=1, act=False)
        self.vit = DINOv3ViT(variant)
        depth = len(self.vit.blocks)
        if tap_layers is None:
            tap_layers = [depth // 4, depth // 2, depth - 1]
        self.tap_layers = sorted(int(i) for i in tap_layers)
        if len(self.tap_layers) != 3:
            raise ValueError(f"DINOv3Backbone: tap_layers 需要 3 个 block 索引（P3/P4/P5），当前 {self.tap_layers}")
        if min(self.tap_layers) < 0 or max(self.tap_layers) >= depth:
            raise ValueError(f"DINOv3Backbone: tap_layers={self.tap_layers} 越界，{variant} depth={depth}")
        self.weights = str(weights) if weights else ""
        if self.weights:
            self.load_pretrained(self.weights)

        c = self.vit.embed_dim
        # P3：lateral 输出 out_ch*4，PixelShuffle(2) 后 /8 且通道回到 out_ch
        self.lateral = nn.ModuleList(Conv(c, ch, k=1, s=1, act=False) for ch in (self.out_ch * 4, self.out_ch, self.out_ch))
        self.p3_up = nn.PixelShuffle(2)
        self.p5_down = Conv(self.out_ch, self.out_ch, k=3, s=2, act=False)

        self.channel = [0, 0, self.out_ch, self.out_ch, self.out_ch]
        self.backbone = True

    # ------------------------------------------------------------------ weights
    def load_pretrained(self, weights: str) -> None:
        path = Path(weights)
        if not path.is_absolute() and not path.is_file():
            # 相对路径回退到 ultralytics 包根目录，YAML 中可写 "weights/dinov3/xxx.pth"
            path = Path(__file__).resolve().parents[2] / path
        if not path.is_file():
            raise FileNotFoundError(
                f"DINOv3Backbone: 权重文件不存在：{path}。请从网盘 /apps/bypy/dinov3_pretrained/ 下载后放到 ultralytics/weights/dinov3/"
            )
        sd = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        missing, unexpected = self.vit.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith("mask_token")]
        if bad:
            raise RuntimeError(
                f"DINOv3Backbone: 权重与 variant={self.vit.variant!r} 不匹配，缺失键：{bad[:8]}…（共 {len(bad)}）。"
                "请确认文件名中的型号与 variant 一致。"
            )
        if unexpected:
            LOGGER.warning(f"DINOv3Backbone: 忽略 {len(unexpected)} 个多余键，例如 {unexpected[:4]}")
        LOGGER.info(f"DINOv3Backbone: 已加载官方权重 {path.name} → {self.vit.variant}")

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> list[torch.Tensor | None]:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            raise TypeError(f"DINOv3Backbone: 输入必须为 4D BCHW Tensor，当前 {type(x).__name__}")
        if x.shape[1] != self.in_chans:
            raise RuntimeError(
                f"DINOv3Backbone: 输入通道不匹配，期望 {self.in_chans}ch，实际 {int(x.shape[1])}ch。"
                "请检查 YAML 第 5 字段模态路由与实际输入。"
            )
        if x.shape[-1] % 32 or x.shape[-2] % 32:
            raise RuntimeError(f"DINOv3Backbone: H/W 需为 32 的倍数，当前 {tuple(x.shape[-2:])}")
        feats = self.vit.forward_features(self.input_proj(x), self.tap_layers)
        p3 = self.p3_up(self.lateral[0](feats[0]))  # /8
        p4 = self.lateral[1](feats[1])  # /16
        p5 = self.p5_down(self.lateral[2](feats[2]))  # /32
        return [None, None, p3, p4, p5]
