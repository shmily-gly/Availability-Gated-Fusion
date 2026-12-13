"""MGCA: Multi-order Gated Context Aggregation.

论文对应: RePRF-Net (JKSU-CIS 2026) §2.4, Eq. (3)(4).

    MGCA(X) = X + γ1 · (G(X) ⊙ V(X))
    X'      = MGCA(X) + γ2 · FFN(MGCA(X))

设计要点（与论文 Table 10 一致）:
- 外壳沿用 YOLO11 的 C3k2 split-concat 结构：一半通道走 shortcut，
  另一半进入 MGCA bottleneck 做重加权；
- 门控分支 G 为 1×1 conv + SiLU，值分支 V 为多阶（多膨胀率）深度卷积；
- FFN 做通道重整，γ1/γ2 为可学习 layer-scale。

实现上直接复用 ultralytics.nn.extraction.moga 的 MultiOrderGatedAggregation
（其内部已含 gate⊙value 的残差与可学习缩放，对应 γ1），本文件补上 FFN 支路 γ2
与 C3k2 外壳。
"""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.nn.modules.conv import Conv

from .moga import MultiOrderGatedAggregation

__all__ = ("MGCA", "C3k2_MGCA")


class MGCA(nn.Module):
    """单尺度 MGCA bottleneck：门控多阶上下文 + 通道重整 FFN。

    输入输出通道数一致（同 MOGA 的约定），可直接替换 C3k2 的 Bottleneck。

    Args:
        c (int): 输入/输出通道数。
        ffn_ratio (float): FFN 隐层扩张比例。
        gamma2_init (float): FFN 残差支路的初始 layer-scale。
    """

    def __init__(self, c: int, ffn_ratio: float = 2.0, gamma2_init: float = 1e-2) -> None:
        super().__init__()
        self.moga = MultiOrderGatedAggregation(dim=c)
        hidden = max(int(c * ffn_ratio), c)
        self.ffn = nn.Sequential(
            Conv(c, hidden, 1, 1),
            Conv(hidden, c, 1, 1, act=False),
        )
        self.gamma2 = nn.Parameter(torch.full((1,), float(gamma2_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.moga(x)  # X + γ1·(G(X) ⊙ V(X))
        return x + self.gamma2 * self.ffn(x)  # X' = MGCA(X) + γ2·FFN(MGCA(X))


class C3k2_MGCA(nn.Module):
    """在 C3k2 的 split-concat 外壳中，把 bottleneck 换成 MGCA。

    参数签名与 ``C3k2`` 对齐，可直接在 YAML 中按 ``C3k2`` 的方式书写，
    便于在 parse_model 的通道推断逻辑中复用 C3K2_CLASS 分支。

    Args:
        c1 (int): 输入通道数。
        c2 (int): 输出通道数。
        n (int): MGCA 重复次数。
        c3k (bool): 兼容 C3k2 签名（MGCA 版本不使用）。
        e (float): 隐藏通道扩张比例。
        g (int): 分组卷积分组数（MGCA 版本不使用）。
        shortcut (bool): 兼容 C3k2 签名（MGCA 版本不使用）。
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(MGCA(self.c) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
