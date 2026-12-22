"""T011：逐像素介质成像（UW-PGSR）。

    I = J · exp(−σ_a · D) + B∞ · (1 − A · exp(−σ_b · D))

J：黑背景下渲染的预乘物体颜色 [3,H,W]；A：累积不透明度 [1,H,W]；D：平面深度 [1,H,W]（相机系 z，场景单位）。
A = 1 时为 Sea-thru 模型 J·T_a + B∞(1 − T_b)；A = 0（视线上没有高斯）时为开阔水体 I = B∞。

两种参数化：
  global：σ_a、σ_b、B∞ 每通道一个标量（9 个参数）；
  dir：   由视线方向经一个小 MLP 给出（类似 WaterSplatting 的方向相关介质），输出逐像素的 9 个值。
σ 用 softplus、B∞ 用 sigmoid 保证范围。`off=True` 时直接返回 J（正确性检查用）。
linear=True（T014）：高斯颜色仍是 sRGB，介质项在线性 RGB 里算：c̄ = J / A 转线性，I_lin = A·c̄_lin·T_a + B∞(1 − A·T_b)，
再转回 sRGB 与图像比较；B∞ 是线性值。合成数据（DTU-Water）就是在线性 RGB 里加的水，sRGB 里的介质模型与它不一致。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


def inv_sigmoid(x: float) -> float:
    return math.log(x / (1 - x))


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


class Medium(nn.Module):
    def __init__(self, mode: str = "global", sigma0: float = 0.05, binf0: float = 0.5, hidden: int = 64,
                 linear: bool = False):
        super().__init__()
        assert mode in ("global", "dir", "off")
        self.mode = mode
        self.linear = linear
        init = torch.tensor([inv_softplus(sigma0)] * 6 + [inv_sigmoid(binf0)] * 3)
        if mode == "dir":
            self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 9))
            nn.init.zeros_(self.mlp[-1].weight)
            with torch.no_grad():
                self.mlp[-1].bias.copy_(init)
        else:
            self.raw = nn.Parameter(init.clone())

    def params(self, dirs: torch.Tensor | None = None):
        """返回 σ_a、σ_b、B∞。global：各 [3,1,1]；dir：各 [3,H,W]（dirs 为 [H,W,3] 世界系单位视线方向）。"""
        if self.mode == "dir":
            raw = self.mlp(dirs).permute(2, 0, 1)            # [9,H,W]
        else:
            raw = self.raw[:, None, None]                    # [9,1,1]
        sa = F.softplus(raw[0:3])
        sb = F.softplus(raw[3:6])
        binf = torch.sigmoid(raw[6:9])
        return sa, sb, binf

    def forward(self, J, A, D, dirs=None):
        if self.mode == "off":
            return J
        sa, sb, binf = self.params(dirs)
        D = D.clamp_min(0)
        Ta = torch.exp(-sa * D)
        Tb = torch.exp(-sb * D)
        if self.linear:
            Jl = A * srgb_to_linear((J / A.clamp_min(1e-4)).clamp(0, 1))
            return linear_to_srgb((Jl * Ta + binf * (1 - A * Tb)).clamp(0, 1))
        return J * Ta + binf * (1 - A * Tb)

    def set_params(self, sigma_a, sigma_b, binf):
        """把 global 介质设成给定值（每通道标量，σ 为场景单位的倒数，B∞ 与 linear 设置一致）。"""
        assert self.mode == "global"
        with torch.no_grad():
            v = [inv_softplus(max(float(x), 1e-6)) for x in sigma_a] + [inv_softplus(max(float(x), 1e-6)) for x in sigma_b] \
                + [inv_sigmoid(min(max(float(x), 1e-4), 1 - 1e-4)) for x in binf]
            self.raw.copy_(torch.tensor(v, device=self.raw.device))

    def restore(self, I, A, D, dirs=None, eps=1e-3):
        """由观测反推物体颜色（只在 A 较大处有意义）：J = (I − B∞(1 − A·T_b)) / T_a，再除以 A 得非预乘颜色。"""
        sa, sb, binf = self.params(dirs)
        Ta = torch.exp(-sa * D.clamp_min(0))
        Tb = torch.exp(-sb * D.clamp_min(0))
        J = (I - binf * (1 - A * Tb)) / Ta.clamp_min(eps)
        return J


def ray_dirs(cam) -> torch.Tensor:
    """PGSR 相机的逐像素世界系单位视线方向 [H,W,3]。"""
    H, W = int(cam.image_height), int(cam.image_width)
    ys, xs = torch.meshgrid(torch.arange(H, device="cuda", dtype=torch.float32) + 0.5,
                            torch.arange(W, device="cuda", dtype=torch.float32) + 0.5, indexing="ij")
    x = (xs - W / 2) / (W / 2) * math.tan(cam.FoVx / 2)
    y = (ys - H / 2) / (H / 2) * math.tan(cam.FoVy / 2)
    d = torch.stack([x, y, torch.ones_like(x)], -1)
    R = cam.world_view_transform[:3, :3]                     # 行向量约定：x_cam = x_world @ R + t
    d = d @ R.T
    return d / d.norm(dim=-1, keepdim=True)
