"""uwgs-a 模型：在 WaterSplatting 上加相机位姿联合优化（T007）。

做法同 nerfstudio splatfacto：训练时用 CameraOptimizer 修正训练视角的 c2w，再交给 WaterSplatting 的 get_outputs
（viewmat 与介质视线方向都由修正后的 c2w 计算）。WaterSplatting 的 project_gaussians 反向提供 viewmat 梯度
（平移精确，旋转为忽略协方差项的近似），因此不需要改 CUDA 代码。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Type

from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras
from torch.nn import Parameter
from water_splatting.water_splatting import WaterSplattingModel, WaterSplattingModelConfig


@dataclass
class UWGSAModelConfig(WaterSplattingModelConfig):
    _target: Type = field(default_factory=lambda: UWGSAModel)
    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode="SO3xR3"))
    """训练视角位姿优化；mode='off' 时与 WaterSplatting 完全相同。"""


class UWGSAModel(WaterSplattingModel):
    config: UWGSAModelConfig

    def populate_modules(self):
        super().populate_modules()
        self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
            num_cameras=self.num_train_data, device="cpu"
        )

    def get_outputs(self, camera: Cameras, obb_box=None):
        if self.training and self.config.camera_optimizer.mode != "off":
            assert camera.shape[0] == 1
            opt_c2w = self.camera_optimizer.apply_to_camera(camera)
            camera = copy.copy(camera)
            camera.camera_to_worlds = opt_c2w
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
