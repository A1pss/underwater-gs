"""uwgs-a 模型：在 WaterSplatting 上加相机位姿联合优化（T007）。

位姿参数化同 nerfstudio splatfacto（CameraOptimizer，SO3xR3）。修正量不加在相机上，而是等价地变换高斯
（见 pose_adj.py），梯度不依赖 project_gaussians 对 viewmat 的近似。最初版本直接修改 c2w，
实测两种做法的位姿梯度几乎相同（SOTRUE 上差 < 4%），前后结果可比。

T008 加两项（默认关闭，关闭时与 T007 完全相同）：
- medium_init：介质闭式初始化。在介质 MLP 输出上加一个常数偏移（forward hook，偏移存在 buffer 里随
  checkpoint 保存），第一次前向时取偏移 = 目标原始值 − 当前 MLP 输出的均值，使训练开始时介质恰好等于
  闭式拟合值（数据集 metadata["medium_init"]，由 scripts/dir_a/fit_medium.py 拟合）。
- depth_weight：深度先验损失 L = Σ w·|log D_render − log D_prior| / Σ w，
  w = 置信度（conf）× 透射率 exp(−σ̄_attn·D_prior)（trans），σ̄_attn 为当前介质衰减系数的通道与方向平均（停梯度）。
  λ 从 depth_lambda 线性降到 0（depth_decay_steps 步）。
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Type

import math

from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras
from torch.nn import Parameter
from water_splatting.water_splatting import WaterSplattingModel, WaterSplattingModelConfig

from uwgs_ns.pose_adj import PoseAdjMixin


@dataclass
class UWGSAModelConfig(WaterSplattingModelConfig):
    _target: Type = field(default_factory=lambda: UWGSAModel)
    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode="SO3xR3"))
    """训练视角位姿优化；mode='off' 时与 WaterSplatting 完全相同。"""
    medium_init: bool = False
    """T008：用 metadata['medium_init'] 的闭式拟合值初始化介质。"""
    medium_init_attn: Literal["bs", "none"] = "bs"
    """衰减系数初值：bs = 取 σ_attn = σ_bs；none = 只初始化 B∞ 与 σ_bs，衰减保持 MLP 原样。"""
    depth_weight: Literal["none", "uniform", "conf", "trans", "conf_trans"] = "none"
    """T008：深度先验损失的逐像素权重。none 表示不用深度先验。"""
    depth_lambda: float = 3.0
    """深度先验损失权重初值（FLSea sub_pier 训练视角上从 0.03~10 选出，见 reports/T008.md）。"""
    depth_decay_steps: int = 15000
    """λ 从 depth_lambda 线性降到 0 所用的步数；≤ 0 表示不衰减。"""
    depth_min_alpha: float = 0.1
    """只在渲染不透明度大于该值的像素上算深度损失（不透明度≈0 处渲染深度无定义）。"""


class UWGSAModel(PoseAdjMixin, WaterSplattingModel):
    config: UWGSAModelConfig

    def populate_modules(self):
        super().populate_modules()
        self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
            num_cameras=self.num_train_data, device="cpu"
        )
        # 介质偏移：始终注册（便于加载 checkpoint），未启用时为 0
        self.register_buffer("medium_offset", torch.zeros(9))
        self.register_buffer("medium_offset_done", torch.zeros((), dtype=torch.bool))
        self._medium_target = None
        meta = self.kwargs.get("metadata") or {}
        if self.config.medium_init:
            mi = meta.get("medium_init")
            assert mi is not None, "medium_init=True 但数据视图下没有 medium_init.json"
            s = float(meta["dataparser_scale"])
            inv_sp = lambda y: math.log(math.expm1(max(y, 1e-6)))  # noqa: E731  softplus 的反函数
            inv_sig = lambda y: math.log(min(max(y, 1e-4), 1 - 1e-4) / (1 - min(max(y, 1e-4), 1 - 1e-4)))  # noqa: E731
            bias = self.medium_density_bias
            rgb = [inv_sig(v) for v in mi["B_inf"]]
            # 拟合在 sparse/0 坐标下进行；nerfstudio 坐标的距离是其 s 倍，系数要除以 s
            bs = [inv_sp(v / s) - bias for v in mi["sigma_bs"]]
            attn = [inv_sp(v / s) - bias for v in mi["sigma_bs"]] if self.config.medium_init_attn == "bs" else None
            # 拟合未收敛（σ 落在网格端点）的通道不初始化，保持 MLP 原样（FLSea tiny_canyon 的教训：
            # σ 顶到上界时 σ_attn = σ_bs 过大，场景一开始就被“水”完全遮住，训练塌掉）
            conv = [bool(x) for x in mi.get("converged", [True] * 3)]
            mask = torch.tensor(conv * 3 if attn is not None else conv * 2 + [False] * 3)
            self._medium_target = (torch.tensor(rgb + bs + (attn or [0.0] * 3)), mask)
        self.medium_mlp.register_forward_hook(self._medium_hook)

    def _medium_hook(self, module, inputs, out):
        out = out.float()
        if self._medium_target is not None and not bool(self.medium_offset_done):
            tgt, mask = self._medium_target
            off = tgt.to(out.device) - out.detach().mean(0)
            off[~mask.to(out.device)] = 0
            self.medium_offset.copy_(off)
            self.medium_offset_done.fill_(True)
        return out + self.medium_offset.to(out.device)

    def get_outputs(self, camera: Cameras, obb_box=None):
        if (self.training and self.config.camera_optimizer.mode != "off" and self._pose_adj is None
                and camera.metadata is not None and "cam_idx" in camera.metadata):
            assert camera.shape[0] == 1
            adj = self.camera_optimizer(torch.tensor([camera.metadata["cam_idx"]], dtype=torch.long))[0]
            return self.get_outputs_with_adj(camera, adj.to(self.device))
        return super().get_outputs(camera, obb_box)

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        gps = super().get_param_groups()
        self.camera_optimizer.get_param_groups(param_groups=gps)
        return gps

    def depth_lambda_now(self) -> float:
        if self.config.depth_weight == "none":
            return 0.0
        if self.config.depth_decay_steps <= 0:  # 不衰减，全程常数
            return self.config.depth_lambda
        return self.config.depth_lambda * max(0.0, 1.0 - self.step / self.config.depth_decay_steps)

    def depth_prior_loss(self, outputs, batch):
        dp = batch["depth_prior"].to(self.device)
        dr = outputs["depth"]
        if dr.shape[:2] != dp.shape[:2]:
            dp = torch.nn.functional.interpolate(dp.permute(2, 0, 1)[None], size=dr.shape[:2], mode="nearest")[0].permute(1, 2, 0)
        valid = (dp > 0) & (outputs["accumulation"].detach() > self.config.depth_min_alpha) & (dr > 0)
        w = valid.float()
        mode = self.config.depth_weight
        if mode in ("conf", "conf_trans"):
            c = batch["conf_prior"].to(self.device)
            if c.shape[:2] != w.shape[:2]:
                c = torch.nn.functional.interpolate(c.permute(2, 0, 1)[None], size=w.shape[:2], mode="nearest")[0].permute(1, 2, 0)
            w = w * c
        if mode in ("trans", "conf_trans"):
            sig = outputs["medium_attn"].detach().mean()
            w = w * torch.exp(-sig * dp)
        diff = (torch.log(dr.clamp_min(1e-6)) - torch.log(dp.clamp_min(1e-6))).abs()
        return (w * diff).sum() / w.sum().clamp_min(1e-6), w

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)
            lam = self.depth_lambda_now()
            if lam > 0 and "depth_prior" in batch:
                l, _ = self.depth_prior_loss(outputs, batch)
                loss_dict["depth_prior_loss"] = lam * l
        return loss_dict

    def get_metrics_dict(self, outputs, batch):
        m = super().get_metrics_dict(outputs, batch)
        if self.training:
            self.camera_optimizer.get_metrics_dict(m)
        return m
