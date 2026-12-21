"""T010：3DGS / 2DGS / PGSR 模型导出渲染图、深度、位姿、内参（训练或测试视角），供统一评测与统一 TSDF 用。

在对应仓库目录下、uwgs-gs 环境运行（需 PYTHONPATH=仓库根目录）：
    cd external/<gaussian-splatting|2d-gaussian-splatting|PGSR>
    python /shares2/mingde/ip/scripts/bench/export_gs.py --kind <3dgs|2dgs|pgsr> -m <模型> --split <train|test> --out <目录>

输出 <out>/renders/<名字>.png（只在 test）、<out>/depth/<名字>.npy、<out>/poses.txt（world-to-camera）、
<out>/intrinsics.json（按渲染分辨率；这几个方法都假设主点在图像中心，内参也按此写，与训练时一致）。

深度：3DGS 用 alpha 加权期望深度（与 T003 相同，Σw = 0 处置 0，不填最大值，便于 TSDF 直接忽略）；
2DGS 用 surf_depth，depth_ratio = 1（中值深度，DTU 设置）；PGSR 用 plane_depth。各方法用自己论文里的几何深度。
"""
import json
import math
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torchvision
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402

p = ArgumentParser()
model = ModelParams(p, sentinel=True)
pipeline = PipelineParams(p)
p.add_argument("--iteration", default=-1, type=int)
p.add_argument("--kind", required=True, choices=["3dgs", "2dgs", "pgsr"])
p.add_argument("--split", default="test", choices=["train", "test"])
p.add_argument("--out", required=True)
args = get_combined_args(p)
ds, pipe = model.extract(args), pipeline.extract(args)
if args.kind == "2dgs":
    pipe.depth_ratio = 1.0
out = Path(args.out)
(out / "depth").mkdir(parents=True, exist_ok=True)
if args.split == "test":
    (out / "renders").mkdir(parents=True, exist_ok=True)

g = GaussianModel(ds.sh_degree)
scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
bg = torch.zeros(3, device="cuda")
cams = scene.getTrainCameras() if args.split == "train" else scene.getTestCameras()


def depth_3dgs(view):
    xyz = g.get_xyz
    w2c = view.world_view_transform.T
    z = (xyz @ w2c[:3, :3].T + w2c[:3, 3])[:, 2:3]
    zmax = z.max().clamp_min(1e-8)
    num = render(view, g, pipe, bg, override_color=(z.clamp_min(0) / zmax).repeat(1, 3))["render"][0] * zmax
    acc = render(view, g, pipe, bg, override_color=torch.ones_like(xyz))["render"][0]
    return torch.where(acc > 1e-4, num / acc.clamp_min(1e-8), torch.zeros_like(num))


poses, intr = [], {}
with torch.no_grad():
    for c in cams:
        name = Path(c.image_name).stem
        o = render(c, g, pipe, bg)
        if args.kind == "3dgs":
            d = depth_3dgs(c)
        elif args.kind == "2dgs":
            d = o["surf_depth"][0]
        else:
            d = o["plane_depth"].squeeze()
        np.save(out / "depth" / f"{name}.npy", d.float().cpu().numpy())
        if args.split == "test":
            torchvision.utils.save_image(o["render"].clamp(0, 1), out / "renders" / f"{name}.png")
        w2c = c.world_view_transform.T.cpu().numpy().astype(np.float64)
        qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        t = w2c[:3, 3]
        poses.append(f"{name} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]}")
        W, H = c.image_width, c.image_height
        intr[name] = {"width": W, "height": H, "fx": W / (2 * math.tan(c.FoVx / 2)),
                      "fy": H / (2 * math.tan(c.FoVy / 2)), "cx": W / 2, "cy": H / 2}
(out / "poses.txt").write_text("\n".join(poses) + "\n")
(out / "intrinsics.json").write_text(json.dumps(intr, indent=1))
print(f"{args.kind} {args.split}: {len(cams)} 张 -> {out}")
