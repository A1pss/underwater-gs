"""uwgs-a 模型：在 WaterSplatting 上加相机位姿联合优化（T007）。

位姿参数化同 nerfstudio splatfacto（CameraOptimizer，SO3xR3）。修正量不加在相机上，而是等价地变换高斯
（见 pose_adj.py），梯度不依赖 project_gaussians 对 viewmat 的近似。最初版本直接修改 c2w，
实测两种做法的位姿梯度几乎相同（SOTRUE 上差 < 4%），前后结果可比。
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Dict, List, Type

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


class UWGSAModel(PoseAdjMixin, WaterSplattingModel):
    config: UWGSAModelConfig

    def populate_modules(self):
        super().populate_modules()
        self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
            num_cameras=self.num_train_data, device="cpu"
        )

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

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss_dict = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)
        return loss_dict

    def get_metrics_dict(self, outputs, batch):
        m = super().get_metrics_dict(outputs, batch)
        if self.training:
            self.camera_optimizer.get_metrics_dict(m)
        return m
