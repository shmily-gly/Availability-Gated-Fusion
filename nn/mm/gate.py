# Multimodal Gate Fusion（健康-效用融合的第二版）
# MMGateFusion / MMFlowAlign / MMGateDetectionModelMixin / mm_random_misalign / mm_theta_to_flow
#
# 与 MMHealthFusion 的区别：
# - 权重：逐像素门控（每模态一张打分图），先屏蔽缺失模态再 softmax；不再有 health/utility/分组路由
# - 交互：各模态特征拼接后的卷积残差（零初始化），缺失模态用可学习 null token 占位
# - 对齐（可选）：以槽位 0 为参考，把其余模态特征重采样到参考坐标系。两种做法：
#     MMFlowAlign（每层自带，需偏移真值监督，配合在线合成错位）；
#     MMCorrAlign（独立一层、各尺度共用，代价体 + soft-argmax，不需要偏移真值，用于本身就错位的数据集）
# - 训练：多视图——骨干只算一次，融合层之后算两遍（全部模态 / 模态子集），丢模态发生在特征级
#
# 约定：槽位 0 是参考模态，标注跟随槽位 0。

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, DWConv

__all__ = ["MMGateFusion", "MMFlowAlign", "MMCorrAlign", "MMGateDetectionModelMixin", "mm_random_misalign",
           "mm_theta_to_flow"]


def _identity_grid(b: int, h: int, w: int, device, dtype=torch.float32) -> torch.Tensor:
    """恒等采样网格 [B,H,W,2]（归一化坐标，align_corners=False）。"""
    eye = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).expand(b, -1, -1)
    return F.affine_grid(eye, (b, 1, h, w), align_corners=False)


def mm_theta_to_flow(theta: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """对齐采样仿射 theta [B,2,3]（归一化坐标）→ 偏移场 [B,2,H,W]（= 采样网格 − 恒等网格，通道序 x,y）。"""
    b = theta.shape[0]
    grid = F.affine_grid(theta.float(), (b, 1, h, w), align_corners=False)
    return (grid - _identity_grid(b, h, w, theta.device)).permute(0, 3, 1, 2)


def mm_random_misalign(img: torch.Tensor, slot_slices: Sequence[slice], p: float, translate: float = 0.05,
                       scale: float = 0.03, degrees: float = 2.0, eligible: Optional[torch.Tensor] = None
                       ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对非参考槽位施加随机仿射错位（训练专用，在 batch 张量上做，真值可精确记录）。

    Args:
        img: [B,C,H,W]，各槽位已按通道拼接、且彼此配准。
        slot_slices: 每个槽位的通道 slice；槽位 0 为参考，不动。
        p: 每个 batch 中被错位的样本比例（按 round(p·可选样本数) 取固定个数，组成稳定）。
        translate: 平移上限，占图像边长的比例（每轴独立均匀采样）。
        scale: 缩放上限（1±scale）。
        degrees: 旋转上限（度）。
        eligible: [B] bool，可被错位的样本（通常 = 参考与其余模态都可用）；None 表示全部。

    Returns:
        img: 错位后的张量（原地修改）。
        theta_align: [B,M,2,3]，把错位后的槽位重采样回参考坐标系的仿射（归一化坐标）；未错位为恒等。
        misaligned: [B] bool。
    """
    b, _, h, w = img.shape
    m = len(slot_slices)
    dev = img.device
    theta_align = torch.eye(2, 3, device=dev).view(1, 1, 2, 3).repeat(b, m, 1, 1)
    misaligned = torch.zeros(b, dtype=torch.bool, device=dev)
    if p <= 0 or m < 2:
        return img, theta_align, misaligned
    cand = torch.arange(b, device=dev) if eligible is None else torch.nonzero(eligible.to(dev)).flatten()
    n = int(round(float(p) * cand.numel()))
    if n <= 0:
        return img, theta_align, misaligned
    idx = cand[torch.randperm(cand.numel(), device=dev)[:n]]
    misaligned[idx] = True
    for s in range(1, m):
        ang = torch.deg2rad((torch.rand(n, device=dev) * 2 - 1) * degrees)
        sc = 1 + (torch.rand(n, device=dev) * 2 - 1) * scale
        t = (torch.rand(n, 2, device=dev) * 2 - 1) * translate * 2  # 归一化坐标跨度为 2
        cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
        # 像素域的 sR 换到归一化坐标：A = S^-1 (sR) S，S = diag(W/2, H/2)
        a = torch.stack([torch.stack([cos, -sin * (h / w)], 1), torch.stack([sin * (w / h), cos], 1)], 1)  # [n,2,2]
        theta_fwd = torch.cat([a, t.unsqueeze(-1)], 2)  # 错位图(x) = 原图(A x + t)
        sl = slot_slices[s]
        src = img[idx, sl].float()
        grid = F.affine_grid(theta_fwd, src.shape, align_corners=False)
        img[idx, sl] = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False).to(img.dtype)
        a_inv = torch.linalg.inv(a)
        theta_align[idx, s] = torch.cat([a_inv, -(a_inv @ t.unsqueeze(-1))], 2)  # 原图(x) = 错位图(A^-1 x − A^-1 t)
    return img, theta_align, misaligned


class MMFlowAlign(nn.Module):
    """把一个模态的特征对齐到参考模态坐标系：预测偏移场（归一化坐标）+ grid_sample 重采样。

    偏移场在 1/2 分辨率上估计（感受野更大）再上采样；输出层零初始化，起点是恒等变换。
    网络输出以"本层特征格"为单位（与输入分辨率/宽高比无关），再换算成归一化坐标；max_disp 为格数上限。
    """

    def __init__(self, c: int, c_r: int = 32, c_h: int = 48, max_disp: float = 16.0):
        super().__init__()
        self.max_disp = max_disp
        self.red_ref = Conv(c, c_r, 1)
        self.red_mov = Conv(c, c_r, 1)
        self.net = nn.Sequential(Conv(2 * c_r, c_h, 3, 2), Conv(c_h, c_h, 3), Conv(c_h, c_h, 3))
        self.out = nn.Conv2d(c_h, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def flow(self, f_ref: torch.Tensor, f_mov: torch.Tensor) -> torch.Tensor:
        """返回 [B,2,H,W] float32 偏移场：对齐后特征(x) = f_mov(x + flow(x))。"""
        h, w = f_ref.shape[-2:]
        x = torch.cat([self.red_ref(f_ref), self.red_mov(f_mov)], 1)
        d = self.out(self.net(x)).float().clamp(-self.max_disp, self.max_disp)  # 单位：特征格
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return d * d.new_tensor([2.0 / w, 2.0 / h]).view(1, 2, 1, 1)  # 格 → 归一化坐标

    @staticmethod
    def warp(f: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        b, _, h, w = f.shape
        grid = _identity_grid(b, h, w, f.device) + flow.float().permute(0, 2, 3, 1)
        return F.grid_sample(f.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False).to(f.dtype)


class MMCorrAlign(nn.Module):
    """相关性对齐层：不需要偏移真值，估计各非参考模态相对槽位 0 的偏移场，供各尺度 MMGateFusion 共用。

    做法（代价体 + soft-argmax）：
    1. 每个模态把多尺度骨干特征映射成一张 L2 归一化的"对齐嵌入"（只用于匹配，不参与融合）；
    2. 在 ±max_disp 格的位移窗口内，逐位移计算参考嵌入与该模态嵌入的相似度（代价体）；
    3. 相似度在局部窗口内平均（聚合证据），按位移做 softmax，取位移的期望作为偏移；
    4. 输出随空间缓慢变化的偏移场（mosaic 下一张训练图里各块的偏移不同，所以不是整图一个数）。
    起点不保证是恒等：锐度初值较高时，未训练的嵌入会给出随机的偏移（不超过位移窗口）；实测训练头几轮
    匹配损失就把它压到有意义的估计上。

    输入 xs = [尺度1的各模态特征..., 尺度2的各模态特征..., mask]（尺度优先；尺度1 分辨率最高，即估计分辨率）
    输出 [B, 2·(M-1), H, W]（归一化坐标，通道序 x,y）：对齐后特征(x) = 原特征(x + flow(x))

    训练信号（都不需要偏移真值）：
    - 下游检测损失经由重采样回传到偏移场；
    - 可选的跨模态匹配损失 last_match（compute_match=True 时计算）：参考嵌入在某位置的特征，应与本图该模态
      位移窗口内的某个位置相似，而与窗口外的位置、以及别的图的位置不相似（对未知偏移取边缘化的对比损失）。
    """

    def __init__(self, c_feats: Sequence[int], n_mod: int, c_e: int = 64, max_disp: int = 4, pool: int = 4,
                 win: int = 5, det_grad: bool = True, detach: bool = True, match_k: int = 128, match_tau: float = 0.1,
                 local_r: int = 0, scale_init: float = 100.0, sub: int = 2):
        """
        Args:
            c_feats: 各输入特征的通道数（尺度优先排列，不含 mask）。
            n_mod: 模态数 M。
            c_e: 对齐嵌入的通道数。
            max_disp: 位移窗口半径（估计分辨率的格数）；stride 8、640 输入时 4 格 = ±32 像素。
            pool, win: 相似度的聚合方式——先 pool×pool 平均池化，再 win×win 滑窗平均。
            det_grad: True 时下游检测损失的梯度回传进本层；False 时输出的偏移场 detach（本层只靠匹配损失训练）。
            detach: True 时输入的骨干特征 detach（本层是"旁路头"，不反过来改骨干特征）。
            match_k, match_tau: 匹配损失每图采样的位置数与温度。
            local_r: >0 时改用峰值邻域内的 soft-argmax（半径 local_r 个位移格）。
            scale_init: soft-argmax 锐度的初值（可学习）。
            sub: 代价体只在每 sub 个位置上取一个参考位置来算（相似度随后本来就要做局部平均，
                 隔点采样对精度影响很小，计算量降为 1/sub²）。
        """
        super().__init__()
        if n_mod < 2 or len(c_feats) % n_mod:
            raise ValueError(f"MMCorrAlign 输入特征数 {len(c_feats)} 必须是模态数 {n_mod} 的整数倍（尺度优先排列）")
        self.M, self.S = n_mod, len(c_feats) // n_mod
        self.D, self.pool, self.win, self.detach = int(max_disp), int(pool), int(win), bool(detach)
        self.det_grad = bool(det_grad)
        self.sub = max(int(sub), 1)
        self.match_k, self.match_tau, self.local_r = int(match_k), float(match_tau), int(local_r)
        # 每个模态独立的嵌入头：各尺度 1x1 → 上采样求和 → 3x3 → 1x1
        self.lat = nn.ModuleList([nn.ModuleList([Conv(c_feats[s * n_mod + m], c_e, 1) for s in range(self.S)])
                                  for m in range(n_mod)])
        self.head = nn.ModuleList([nn.Sequential(Conv(c_e, c_e, 3), nn.Conv2d(c_e, c_e, 1)) for _ in range(n_mod)])
        self.logit_scale = nn.Parameter(torch.tensor(math.log(float(scale_init))))  # soft-argmax 的锐度（可学习）
        d = torch.arange(-self.D, self.D + 1, dtype=torch.float32)
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        self.register_buffer("disp", torch.stack([dx.flatten(), dy.flatten()], 0), persistent=False)  # [2,K] (x,y)
        self.align_enabled = True
        self.compute_match = False
        self.cache_eval = False
        self.last_match = self.last_flow = self.last_valid = None

    def embed(self, feats: Sequence[torch.Tensor], m: int) -> torch.Tensor:
        """模态 m 的多尺度特征 → [B,c_e,H,W] 的 L2 归一化嵌入（float32）。"""
        size = feats[0].shape[-2:]
        x = 0
        for s, f in enumerate(feats):
            y = self.lat[m][s](f.detach() if self.detach else f)
            x = x + (y if s == 0 else F.interpolate(y, size=size, mode="bilinear", align_corners=False))
        return F.normalize(self.head[m](x).float(), dim=1)

    def cost_volume(self, e_ref: torch.Tensor, e_mov: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """逐位移相似度 [B,K,H/sub,W/sub]（K=(2D+1)²，位移顺序与 self.disp 一致）及其有效性 [1,K,H/sub,W/sub]。"""
        d, s = self.D, getattr(self, "sub", 1)
        h, w = e_ref.shape[-2:]
        pad = F.pad(e_mov, (d, d, d, d))
        ones = F.pad(e_ref.new_ones(1, 1, h, w), (d, d, d, d))
        ref = e_ref[:, :, ::s, ::s]
        corr, valid = [], []
        for iy in range(2 * d + 1):
            for ix in range(2 * d + 1):
                corr.append((ref * pad[:, :, iy:iy + h:s, ix:ix + w:s]).sum(1))
                valid.append(ones[:, 0, iy:iy + h:s, ix:ix + w:s])
        return torch.stack(corr, 1), torch.stack(valid, 1)

    def flow_from_embeddings(self, e_ref: torch.Tensor, e_mov: torch.Tensor) -> torch.Tensor:
        """两张嵌入 → 偏移场 [B,2,H,W]（归一化坐标）。"""
        h, w = e_ref.shape[-2:]
        corr, valid = self.cost_volume(e_ref, e_mov)
        pool = max(self.pool // getattr(self, "sub", 1), 1)     # 代价体已隔点采样，池化倍数相应减小
        if pool > 1:
            corr = F.avg_pool2d(corr, pool, pool, ceil_mode=True, count_include_pad=False)
            valid = F.avg_pool2d(valid, pool, pool, ceil_mode=True, count_include_pad=False)
        if self.win > 1:
            corr = F.avg_pool2d(corr, self.win, 1, self.win // 2, count_include_pad=False)
            valid = F.avg_pool2d(valid, self.win, 1, self.win // 2, count_include_pad=False)
        agg = corr / valid.clamp_min(1e-3)                      # 局部窗口内的平均相似度
        agg = agg.masked_fill(valid < 0.05, -1.0)               # 几乎总落在画面外的位移不参与
        p = torch.softmax(self.logit_scale.exp().clamp(max=200.0) * agg, 1)       # [B,K,h',w']
        disp = self.disp.to(p)
        if self.local_r > 0:
            # 峰值邻域内的 soft-argmax：全窗口取期望会被背景概率拉向 0（系统性低估）；只在峰值附近取期望，
            # 再按"峰值邻域占的概率质量"加权——分布平坦（没把握）时权重为 0，输出仍是恒等。
            k1, r = 2 * self.D + 1, self.local_r
            peak = p.argmax(1, keepdim=True)                                      # [B,1,h',w']
            by = torch.arange(k1, device=p.device).repeat_interleave(k1).view(1, -1, 1, 1)
            bx = torch.arange(k1, device=p.device).repeat(k1).view(1, -1, 1, 1)
            near = ((by - peak // k1).abs() <= r) & ((bx - peak % k1).abs() <= r)
            p_loc = p * near
            conf = p_loc.sum(1, keepdim=True)
            c0 = float((2 * r + 1) ** 2) / float(k1 * k1)                         # 均匀分布时的邻域质量
            gate = ((conf - c0) / (1 - c0)).clamp(0, 1)
            cells = gate * torch.einsum("bkhw,ck->bchw", p_loc / conf.clamp_min(1e-6), disp)
        else:
            cells = torch.einsum("bkhw,ck->bchw", p, disp)                        # 位移期望（估计分辨率的格）
        cells = F.interpolate(cells, size=(h, w), mode="bilinear", align_corners=False)
        return cells * cells.new_tensor([2.0 / w, 2.0 / h]).view(1, 2, 1, 1)      # 格 → 归一化坐标

    def match_loss(self, e_ref: torch.Tensor, e_mov: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """跨模态匹配损失（对未知偏移取边缘化的对比损失）。

        对参考嵌入随机取 match_k 个位置：正样本 = 本图 e_mov 中位移窗口内的全部位置（不知道哪个才是对的，取 logsumexp）；
        负样本 = 本图窗口外的位置 + batch 内下一张图的全部位置（后者防止"只编码位置"的捷径）。
        """
        b, c, h, w = e_ref.shape
        k = min(self.match_k, h * w)
        idx = torch.randint(0, h * w, (b, k), device=e_ref.device)
        q = e_ref.flatten(2).gather(2, idx.unsqueeze(1).expand(b, c, k)).transpose(1, 2)        # [B,k,C]
        own = torch.bmm(q, e_mov.flatten(2)) / self.match_tau                                   # [B,k,HW]
        other = torch.bmm(q, e_mov.roll(1, 0).flatten(2)) / self.match_tau                      # [B,k,HW]
        gy = torch.arange(h, device=idx.device).repeat_interleave(w)
        gx = torch.arange(w, device=idx.device).repeat(h)
        qy, qx = idx // w, idx % w
        pos = ((gy.view(1, 1, -1) - qy.unsqueeze(-1)).abs() <= self.D) & \
              ((gx.view(1, 1, -1) - qx.unsqueeze(-1)).abs() <= self.D)                          # [B,k,HW]
        lp = torch.logsumexp(own.masked_fill(~pos, float("-inf")), -1)
        la = torch.logsumexp(torch.cat([own, other], -1), -1)
        per = (la - lp).mean(1)                                                                 # [B]
        # 下一张图不可用（或 batch 只有一张）时该样本不计
        ok = valid * valid.roll(1, 0) if b > 1 else valid * 0
        return (per * ok).sum() / ok.sum().clamp_min(1.0)

    def forward(self, *xs):
        if len(xs) == 1 and isinstance(xs[0], (list, tuple)):
            xs = xs[0]
        feats, mask = xs[:-1], xs[-1]
        b = feats[0].shape[0]
        h, w = feats[0].shape[-2:]
        a = (F.adaptive_avg_pool2d(mask.float(), 1).flatten(1) > 0.5).float()                   # [B,M]
        per_mod = [[feats[s * self.M + m] for s in range(self.S)] for m in range(self.M)]
        if not self.align_enabled:
            self.last_match = self.last_flow = self.last_valid = None
            return feats[0].new_zeros(b, 2 * (self.M - 1), h, w, dtype=torch.float32)
        e_ref = self.embed(per_mod[0], 0)
        flows, valids, match = [], [], []
        for m in range(1, self.M):
            e_mov = self.embed(per_mod[m], m)
            valid = a[:, 0] * a[:, m]                                                           # [B]
            flows.append(self.flow_from_embeddings(e_ref, e_mov) * valid.view(b, 1, 1, 1))
            valids.append(valid)
            if self.training and self.compute_match:
                match.append(self.match_loss(e_ref, e_mov, valid))
        out = torch.cat(flows, 1)
        if self.training or self.cache_eval:
            self.last_flow = out.detach()
            self.last_valid = torch.stack(valids, 1)
            self.last_match = torch.stack(match).mean() if match else None
        return out if self.det_grad else out.detach()


class MMGateFusion(nn.Module):
    """门控融合层。

    输入 xs = [f_0, ..., f_{M-1}, mask]，mask 为 [B,M,H,W] availability（1=该模态可用）。
    align="ext" 时输入末尾多一个外部偏移场 [B,2·(M-1),h,w]（来自 MMCorrAlign，任意分辨率，归一化坐标）。
    输出 [B,c_out,H,W]；多视图训练时输出 [V·B,c_out,H,W]（视图 0 = 全部可用模态，排在前 B 个）。

    align 取值：
    - False：不对齐
    - True：本层自带 MMFlowAlign（需要偏移真值监督，配合在线合成错位使用）
    - "ext"：使用外部偏移场。此时训练的各个视图都用对齐后的特征——即使该视图丢掉了参考模态，
      偏移仍由完整输入估计出来，这样"只留非参考模态"的视图与标注（跟随参考模态）才对得上，
      该视图的定位损失也成为偏移估计的监督。推理时参考模态真的缺失则偏移为 0。

    运行期属性：
    - view_keep: None 或 [V,B,M]（1=该视图保留该模态），由模型 loss 在每步前向前设置，仅训练态生效
    - align_enabled: False 时偏移场强制为 0（评测消融用）
    - cache_eval: True 时评测态也缓存 last_*（默认只在训练态缓存，避免写进 checkpoint）
    """

    # 类级默认值：早先保存的 checkpoint（整对象 pickle）里没有这个实例属性，加载后回落到这里
    ext_align = False

    def __init__(self, c_in_list: Sequence[int], c_out: int, align=False, norm: str = "gn"):
        super().__init__()
        if norm not in {"gn", "bn"}:
            raise ValueError(f"MMGateFusion norm 只支持 'gn' | 'bn'，收到 {norm!r}")
        if align not in (False, True, "ext"):
            raise ValueError(f"MMGateFusion align 只支持 False | True | 'ext'，收到 {align!r}")
        self.ext_align = align == "ext"
        align = align is True
        self.M = len(c_in_list) - 1
        self.c_out = c_out
        self.proj = nn.ModuleList([Conv(c, c_out, 1) for c in c_in_list[:-1]])
        self.gate = nn.ModuleList([nn.Conv2d(c_out, 1, 1) for _ in range(self.M)])
        for g in self.gate:  # 零初始化：起点是可用模态上的均匀平均
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self.null = nn.Parameter(torch.zeros(self.M, c_out, 1, 1))
        nn.init.normal_(self.null, std=0.02)
        self.mix = nn.Sequential(Conv(self.M * c_out, c_out, 1), DWConv(c_out, c_out, 3), Conv(c_out, c_out, 1, act=False))
        nn.init.zeros_(self.mix[-1].bn.weight)  # 交互残差零初始化
        # 输出归一化默认用逐样本的 GroupNorm：几路特征取平均后的方差比单路小（旧模型实测单模态/全模态
        # 融合输出方差比 1.3~2.2），BN 是批级统计，消不掉同一 batch 内不同视图之间的尺度差。
        if norm == "gn":
            groups = 16 if c_out % 16 == 0 else (8 if c_out % 8 == 0 else 1)
            self.fuse = nn.Sequential(nn.Conv2d(c_out, c_out, 1, bias=False), nn.GroupNorm(groups, c_out), nn.SiLU())
        else:
            self.fuse = Conv(c_out, c_out, 1)
        self.align = nn.ModuleList([MMFlowAlign(c_out) for _ in range(self.M - 1)]) if align else None
        self.view_keep = None
        self.align_enabled = True
        self.cache_eval = False
        self.last_weights = self.last_flow = self.last_flow_valid = self.last_res_ratio = None

    def forward(self, *xs):
        if len(xs) == 1 and isinstance(xs[0], (list, tuple)):
            xs = xs[0]
        ext_flow = None
        if self.ext_align:
            ext_flow, xs = xs[-1], xs[:-1]
        raw = [p(x) for p, x in zip(self.proj, xs[:-1])]
        b = raw[0].shape[0]
        dtype = raw[0].dtype
        a = (F.adaptive_avg_pool2d(xs[-1].float(), 1).flatten(1) > 0.5).to(dtype)  # [B,M] 硬 0/1

        # ---- 对齐：其余模态 → 槽位 0 坐标系（仅当两者都可用）----
        aligned, flows, flow_valid = raw, None, None
        if self.align is not None:
            aligned, flows, flow_valid = [raw[0]], [], []
            for i in range(1, self.M):
                valid = a[:, 0] * a[:, i]  # [B]
                if self.align_enabled:
                    flow = self.align[i - 1].flow(raw[0], raw[i]) * valid.view(b, 1, 1, 1).float()
                else:
                    flow = raw[i].new_zeros(b, 2, *raw[i].shape[-2:], dtype=torch.float32)
                warped = self.align[i - 1].warp(raw[i], flow)
                aligned.append(torch.where(valid.view(b, 1, 1, 1) > 0, warped, raw[i]))
                flows.append(flow)
                flow_valid.append(valid)
            flow_valid = torch.stack(flow_valid, 1)  # [B,M-1]
        elif ext_flow is not None and self.align_enabled:
            # 外部偏移场（MMCorrAlign）：任一模态不可用的样本其偏移已为 0
            fl = ext_flow.float()
            if fl.shape[-2:] != raw[0].shape[-2:]:
                fl = F.interpolate(fl, size=raw[0].shape[-2:], mode="bilinear", align_corners=False)
            aligned = [raw[0]] + [MMFlowAlign.warp(raw[i], fl[:, 2 * (i - 1):2 * i]) for i in range(1, self.M)]

        # ---- 多视图展开（特征级丢模态，仅训练态）----
        keep = self.view_keep if self.training else None
        if keep is not None:
            v = keep.shape[0]
            a_v = (a.unsqueeze(0) * keep.to(a)).reshape(v * b, self.M)
            raw_v = [torch.cat([t] * v, 0) for t in raw]
            ali_v = raw_v if aligned is raw else [torch.cat([t] * v, 0) for t in aligned]
        else:
            a_v, raw_v, ali_v = a, raw, aligned
        on = a_v.view(-1, self.M, 1, 1) > 0  # [VB,M,1,1]
        if self.align is not None:
            # 参考槽位不在该视图里时无从对齐：其余模态用未对齐特征（与推理时参考缺失一致）
            feats = [ali_v[0]] + [torch.where(on[:, 0:1], ali_v[i], raw_v[i]) for i in range(1, self.M)]
        else:
            feats = ali_v  # 含 align="ext"：各视图都用对齐后的特征（见类注释）

        # ---- 逐像素门控：先屏蔽缺失模态，再 softmax ----
        logits = torch.cat([g(f) for g, f in zip(self.gate, feats)], 1).float()  # [VB,M,H,W]
        w = torch.softmax(logits.masked_fill(~on, float("-inf")), 1)
        w = torch.nan_to_num(w, nan=0.0).to(dtype)  # 全缺失的样本 → 权重全 0
        base = sum(w[:, i:i + 1] * feats[i] for i in range(self.M))

        # ---- 交互残差：缺失模态用 null token 占位 ----
        filled = [torch.where(on[:, i:i + 1], feats[i], self.null[i].to(dtype).expand_as(feats[i]))
                  for i in range(self.M)]
        res = self.mix(torch.cat(filled, 1))
        out = self.fuse(base + res)

        if self.training or self.cache_eval:
            self.last_weights = w[:b].detach().float().mean((2, 3))  # [B,M] 视图 0 的平均门控权重
            rb, rr = base[:b].detach().float(), res[:b].detach().float()
            self.last_res_ratio = rr.pow(2).mean().sqrt() / rb.pow(2).mean().sqrt().clamp_min(1e-6)
            self.last_flow = flows if self.training else (None if flows is None else [f.detach() for f in flows])
            self.last_flow_valid = flow_valid
        return out


class MMGateDetectionModelMixin:
    """门控融合检测模型的 loss 扩展：多视图检测损失 + 偏移场监督 + 跨模态匹配损失。

    - mm_views=True（训练态）：每个样本算两个视图——全部可用模态 / 一个模态子集，检测损失按
      (L_full + λ·L_part) / (1 + λ) 合成，λ = mm_view_weight
    - batch 含 mm_align_theta（由训练器的合成错位写入）时，对 MMFlowAlign 的偏移场做真值监督，权重 mm_flow_weight
    - 含 MMCorrAlign 且 mm_match_weight>0 时，加上不需要真值的跨模态匹配损失
    """

    VIEW_WEIGHT = 1.0
    FLOW_WEIGHT = 1.0
    MATCH_WEIGHT = 0.0
    _mm_aux_plain_keys = ("flow_epe_px", "res_ratio", "flow_px")  # 写入 CSV 时不加 _loss 后缀的统计量

    def _corr_aligns(self) -> List[MMCorrAlign]:
        mods = self.model.modules() if hasattr(self, "model") else self.modules()
        return [m for m in mods if isinstance(m, MMCorrAlign)]

    def _gate_fusions(self) -> List[MMGateFusion]:
        mods = self.model.modules() if hasattr(self, "model") else self.modules()
        return [m for m in mods if isinstance(m, MMGateFusion)]

    def _concat_mask(self, batch):
        from ultralytics.nn.mm.health import MMHealthDetectionModelMixin

        return MMHealthDetectionModelMixin._concat_mask(self, batch)

    @staticmethod
    def _partial_keep(avail: torch.Tensor, misaligned: torch.Tensor) -> torch.Tensor:
        """为"模态子集"视图抽样保留矩阵 [B,M]。

        - 只有 ≥2 个可用模态的样本才会丢模态；
        - 被合成错位的样本必须保留槽位 0（标注跟随槽位 0，否则内容与标注错开）；
        - M==2 时按固定配额：一半样本只留槽位 1，其余只留槽位 0（每个 batch 组成稳定）。
        """
        b, m = avail.shape
        keep = (avail > 0).to(avail)
        multi = keep.sum(1) >= 2
        cand = torch.nonzero(multi).flatten()
        if cand.numel() == 0:
            return keep
        if m == 2:
            free = cand[~misaligned[cand]]
            free = free[torch.randperm(free.numel(), device=free.device)]
            b_only = free[: int(round(cand.numel() / 2))]
            keep[cand, 1] = 0
            keep[b_only, 0] = 0
            keep[b_only, 1] = 1
            return keep
        for i in cand.tolist():
            idx = torch.nonzero(keep[i]).flatten()
            must_ref = bool(misaligned[i]) and bool(keep[i, 0] > 0)
            while True:
                bits = torch.rand(idx.numel(), device=avail.device) < 0.5
                if must_ref:
                    bits[0] = True
                if 0 < int(bits.sum()) < idx.numel():
                    break
            keep[i, idx[~bits]] = 0
        return keep

    def _sample_view_keep(self, batch, b: int, m: int, device) -> torch.Tensor:
        avail = batch.get("mm_avail")
        avail = torch.ones(b, m, device=device) if avail is None else torch.as_tensor(avail).to(device).float()
        mis = batch.get("mm_misaligned")
        mis = torch.zeros(b, dtype=torch.bool, device=device) if mis is None else torch.as_tensor(mis).to(device).bool()
        return torch.stack([torch.ones_like(avail), self._partial_keep(avail, mis)], 0)  # [2,B,M]

    def flow_loss(self, batch):
        """偏移场监督：与合成错位真值的端点误差（按输入像素计，损失 = EPE/8）。无真值或无对齐模块返回 (None, None)。"""
        theta = batch.get("mm_align_theta")
        fusions = [f for f in self._gate_fusions() if f.align is not None and f.last_flow]
        if theta is None or not fusions:
            return None, None
        h_img, w_img = batch["img"].shape[-2:]
        mis = batch.get("mm_misaligned")
        num, den, epe_num, epe_den = 0.0, 0.0, 0.0, 0.0
        for f in fusions:
            for j, flow in enumerate(f.last_flow):  # 模态 j+1
                gt = mm_theta_to_flow(theta[:, j + 1].to(flow.device), *flow.shape[-2:])
                px = flow.new_tensor([w_img / 2, h_img / 2]).view(1, 2, 1, 1)
                epe = ((flow - gt) * px).pow(2).sum(1).add(1e-6).sqrt().mean((1, 2))  # [B] 输入像素
                valid = f.last_flow_valid[:, j].float()
                num = num + (epe * valid).sum()
                den = den + valid.sum()
                if mis is not None:
                    sel = valid * mis.to(valid.device).float()
                    epe_num = epe_num + (epe.detach() * sel).sum()
                    epe_den = epe_den + sel.sum()
        if not torch.is_tensor(den) or float(den) <= 0:
            return None, None
        epe_mis = (epe_num / epe_den) if torch.is_tensor(epe_den) and float(epe_den) > 0 else None
        return num / den / 8.0, epe_mis

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is not None:  # 验证器路径：外部已前向，单视图
            return self.criterion(preds, batch)
        x = self._concat_mask(batch)
        fusions = self._gate_fusions()
        b = x.shape[0]
        keep = None
        if self.training and bool(getattr(self, "mm_views", False)) and fusions:
            keep = self._sample_view_keep(batch, b, fusions[0].M, x.device)
        for f in fusions:
            f.view_keep = keep
        corrs = self._corr_aligns()
        match_w = float(getattr(self, "mm_match_weight", self.MATCH_WEIGHT))
        for ca in corrs:
            ca.compute_match = self.training and match_w > 0
        try:
            preds = self.forward(x)
        finally:
            for f in fusions:
                f.view_keep = None
            for ca in corrs:
                ca.compute_match = False

        stats = {}
        if keep is None:
            total, items = self.criterion(preds, batch)
            stats["det_full"] = items.sum()
        else:
            feats = preds[1] if isinstance(preds, tuple) else preds
            v = keep.shape[0]
            if feats[0].shape[0] != v * b:
                raise RuntimeError(
                    f"多视图训练要求检测头只接 MMGateFusion 的输出：期望 batch={v * b}，实际 {feats[0].shape[0]}"
                )
            l_full, it_full = self.criterion([p[:b] for p in feats], batch)
            l_part, it_part = self.criterion([p[b:2 * b] for p in feats], batch)
            lam = float(getattr(self, "mm_view_weight", self.VIEW_WEIGHT))
            total = (l_full + lam * l_part) / (1 + lam)
            items = (it_full + lam * it_part) / (1 + lam)
            stats["det_full"], stats["det_part"] = it_full.sum(), it_part.sum()

        flow, epe = self.flow_loss(batch)
        if flow is not None:
            total = total.clone()
            total[0] = total[0] + float(getattr(self, "mm_flow_weight", self.FLOW_WEIGHT)) * flow * b
            stats["flow"] = flow
            if epe is not None:
                stats["flow_epe_px"] = epe
        # 相关性对齐层：跨模态匹配损失（无真值）+ 估计偏移的平均幅度（输入像素，仅统计）
        h_img, w_img = x.shape[-2:]
        for ca in corrs:
            if ca.last_match is not None:
                total = total.clone()
                total[0] = total[0] + match_w * ca.last_match * b
                stats["match"] = ca.last_match
            if ca.last_flow is not None and ca.last_valid is not None:
                fl = ca.last_flow.float()
                mag = torch.zeros(b, device=fl.device)
                for j in range(fl.shape[1] // 2):
                    mag = mag + ((fl[:, 2 * j] * w_img / 2) ** 2 + (fl[:, 2 * j + 1] * h_img / 2) ** 2).sqrt().mean((1, 2))
                valid = ca.last_valid.float().amax(1)
                if float(valid.sum()) > 0:
                    stats["flow_px"] = (mag / max(fl.shape[1] // 2, 1) * valid).sum() / valid.sum()
            ca.last_match = ca.last_flow = ca.last_valid = None
        self._record_gate_stats(stats, fusions)
        for f in fusions:
            f.last_flow = f.last_flow_valid = f.last_weights = f.last_res_ratio = None
        return total, items

    def _record_gate_stats(self, stats, fusions):
        """按 step 缓存分项统计（detach），由训练器在 epoch 末汇总写入日志与 CSV。"""
        acc = getattr(self, "_mm_aux_acc", None)
        if acc is None:
            acc = self._mm_aux_acc = {}
        for k, v in stats.items():
            acc.setdefault(k, []).append(v.detach().float().reshape(()))
        ws = [f.last_weights for f in fusions if f.last_weights is not None]
        if ws:
            acc.setdefault("gate", []).append(torch.stack(ws, 0).mean(0).mean(0))  # [M]
        rs = [f.last_res_ratio for f in fusions if f.last_res_ratio is not None]
        if rs:
            acc.setdefault("res_ratio", []).append(torch.stack(rs).mean().reshape(()))
