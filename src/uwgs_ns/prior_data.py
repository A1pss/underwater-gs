"""T008：带前馈深度先验的数据集。

每张图额外返回
    depth_prior [H, W, 1]：前馈深度（相机系 z），已乘 dataparser 尺度，与渲染深度同单位；无效处为 0。
    conf_prior  [H, W, 1]：前馈置信度归一化到 [0, 1]。DA3 的置信度形如 1 + exp(x)（最小为 1，表示无信心），
                          所以用 (c − 1) / (该图 95 百分位 − 1) 再截断到 [0, 1]。

先验文件放在数据视图目录下：<view>/prior/depth/<stem>.npy、<view>/prior/conf/<stem>.npy（T004 的输出，
推理分辨率），这里按最近邻缩放到训练图分辨率。<view> 由图像路径推出（<view>/images[_N]/<name>）。
<view>/medium_init.json（scripts/dir_a/fit_medium.py 生成）若存在，读进 metadata["medium_init"]；
metadata["dataparser_scale"] 给模型把介质系数换算到 nerfstudio 坐标。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.datasets.base_dataset import InputDataset

from uwgs_ns.prior_utils import normalize_conf


def view_dir_of(image_path: Path) -> Path:
    return Path(image_path).parent.parent


class PriorDepthDataset(InputDataset):
    exclude_batch_keys_from_device = InputDataset.exclude_batch_keys_from_device

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0):
        super().__init__(dataparser_outputs, scale_factor)
        self.view = view_dir_of(self._dataparser_outputs.image_filenames[0])
        self.prior = self.view / "prior"
        self.ds_scale = float(self._dataparser_outputs.dataparser_scale)
        self.metadata["dataparser_scale"] = self.ds_scale
        mi = self.view / "medium_init.json"
        if mi.exists():
            self.metadata["medium_init"] = json.loads(mi.read_text())

    def get_metadata(self, data: Dict) -> Dict:
        name = Path(self._dataparser_outputs.image_filenames[data["image_idx"]]).stem
        h, w = data["image"].shape[:2]
        dp = self.prior / "depth" / f"{name}.npy"
        if not dp.exists():
            return {}
        d = np.load(dp).astype(np.float32)
        c = normalize_conf(np.load(self.prior / "conf" / f"{name}.npy").astype(np.float32))
        d = np.where(np.isfinite(d) & (d > 0), d, 0.0)
        t = torch.from_numpy(np.stack([d, c]))[None]
        t = F.interpolate(t, size=(h, w), mode="nearest")[0]
        return {"depth_prior": (t[0] * self.ds_scale)[..., None], "conf_prior": t[1][..., None]}
