"""T005/T006：导出 2DGS 模型训练视角的渲染深度（surf_depth）、位姿、内参，供 eval/tsdf.py 统一融合。

在 external/2d-gaussian-splatting 下运行（需 PYTHONPATH=仓库根目录）：
    python /shares2/mingde/ip/scripts/baselines/export_2dgs_depth.py -s <数据> -m <模型> --out <目录> [--mask]
输出 <out>/depth/<name>.npy、<out>/poses.txt（world-to-camera，qw qx qy qz tx ty tz）、<out>/intrinsics.json。
注意：DTU 上训练和 render 都用了 --depth_ratio 1.0（中值深度），导出时也要传，否则默认 0（期望深度），Chamfer 会差很多（scan24：0.64 对 0.51）。
--mask：有物体掩膜时（DTU）把背景深度置 0，与 2DGS 自带 TSDF 提取一致。
"""
import json
import math
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402

p = ArgumentParser()
model = ModelParams(p, sentinel=True)
pipeline = PipelineParams(p)
p.add_argument("--iteration", default=-1, type=int)
p.add_argument("--out", required=True)
p.add_argument("--mask", action="store_true")
p.add_argument("--split", default="train", choices=["train", "test"])
args = get_combined_args(p)
ds, pipe = model.extract(args), pipeline.extract(args)
g = GaussianModel(ds.sh_degree)
scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
cams = scene.getTrainCameras() if args.split == "train" else scene.getTestCameras()
os.makedirs(f"{args.out}/depth", exist_ok=True)
poses, intr = [], {}
with torch.no_grad():
    for c in cams:
        d = render(c, g, pipe, bg)["surf_depth"][0]
        if args.mask and getattr(c, "gt_alpha_mask", None) is not None:
            d[c.gt_alpha_mask[0] < 0.5] = 0
        np.save(f"{args.out}/depth/{c.image_name}.npy", d.cpu().numpy().astype(np.float32))
        w2c = c.world_view_transform.T.cpu().numpy().astype(np.float64)
        qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        t = w2c[:3, 3]
        poses.append(f"{c.image_name} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]}")
        W, H = c.image_width, c.image_height
        fx = W / (2 * math.tan(c.FoVx / 2)); fy = H / (2 * math.tan(c.FoVy / 2))
        intr[c.image_name] = {"width": W, "height": H, "fx": fx, "fy": fy, "cx": W / 2, "cy": H / 2}
open(f"{args.out}/poses.txt", "w").write("\n".join(poses) + "\n")
json.dump(intr, open(f"{args.out}/intrinsics.json", "w"), indent=1)
print(f"{len(cams)} 张 -> {args.out}")
