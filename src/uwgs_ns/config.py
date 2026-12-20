"""uwgs-a 方法配置：复制 WaterSplatting 默认配置（15k 步、同一套学习率），模型换成 UWGSAModel。

相机位姿优化器学习率沿用 splatfacto 默认（1e-4 → 5e-7，1000 步预热），
WaterSplatting 原配置里那组 camera_opt（1e-3）没有被它的模型使用，这里覆盖掉。
"""

import copy

from nerfstudio.engine.optimizers import AdamOptimizerConfig
from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
from nerfstudio.plugins.types import MethodSpecification
from water_splatting.water_splatting_config import NUM_STEPS, water_splatting_method

from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanager

from uwgs_ns.model import UWGSAModelConfig
from uwgs_ns.prior_data import PriorDepthDataset



def make_config(name, cam_lr, cam_lr_final, prior=False):
    cfg = copy.deepcopy(water_splatting_method.config)
    if prior:  # T008：数据集额外读前馈深度与置信度（<view>/prior/）
        cfg.pipeline.datamanager._target = FullImageDatamanager[PriorDepthDataset]
    cfg.method_name = name
    old = cfg.pipeline.model
    cfg.pipeline.model = UWGSAModelConfig(**{k: getattr(old, k) for k in old.__dataclass_fields__ if k != "_target"})
    cfg.optimizers["camera_opt"] = {
        "optimizer": AdamOptimizerConfig(lr=cam_lr, eps=1e-15),
        "scheduler": ExponentialDecaySchedulerConfig(lr_final=cam_lr_final, max_steps=NUM_STEPS, warmup_steps=1000,
                                                     lr_pre_warmup=0),
    }
    return cfg


uwgs_a_method = MethodSpecification(config=make_config("uwgs-a", 1e-4, 5e-7),
                                    description="方向 A：WaterSplatting + 前馈初始化 + 位姿联合优化")
# 位姿学习率 1e-3（WaterSplatting 原配置里未被使用的 camera_opt 组的取值），用于学习率选择
uwgs_a_lr3_method = MethodSpecification(config=make_config("uwgs-a-lr3", 1e-3, 5e-6),
                                        description="uwgs-a，位姿学习率 1e-3")
# T008：读前馈深度先验的版本；介质初始化与深度权重用 --pipeline.model.medium-init / --pipeline.model.depth-weight 打开
uwgs_a2_method = MethodSpecification(config=make_config("uwgs-a2", 1e-4, 5e-7, prior=True),
                                     description="uwgs-a + 介质闭式初始化 / 前馈深度先验（T008）")
