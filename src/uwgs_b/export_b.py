"""T011：UW-PGSR 模型导出。在 external/PGSR 目录下运行（PYTHONPATH 含仓库根目录）：
    python /shares2/mingde/ip/src/uwgs_b/export_b.py -m <模型> --split <train|test> --out <目录>
输出与 scripts/bench/export_gs.py 相同：renders/（带水渲染 I，只在 test）、restored/（复原图 J / A，只在 test）、
depth/（平面深度）、poses.txt、intrinsics.json；另写 medium.json（global 模式的 σ_a、σ_b、B∞）。
没有 medium.pt（介质关闭）时 renders 就是 PGSR 的渲染图。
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402

from uwgs_b.medium import Medium, ray_dirs  # noqa: E402
from uwgs_b.pgsr_render import render  # noqa: E402

p = ArgumentParser()
model = ModelParams(p, sentinel=True)
pipeline = PipelineParams(p)
p.add_argument("--iteration", default=-1, type=int)
p.add_argument("--split", default="test", choices=["train", "test"])
p.add_argument("--out", required=True)
args = get_combined_args(p)
ds, pipe = model.extract(args), pipeline.extract(args)
out = Path(args.out)
(out / "depth").mkdir(parents=True, exist_ok=True)
g = GaussianModel(ds.sh_degree)
scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
it = scene.loaded_iter
mp = Path(ds.model_path) / "point_cloud" / f"iteration_{it}" / "medium.pt"
medium = None
if mp.exists():
    ck = torch.load(mp)
    medium = Medium(ck["mode"], linear=ck.get("linear", False)).cuda()
    medium.load_state_dict(ck["state"])
    medium.eval()
bg = torch.zeros(3, device="cuda")
cams = scene.getTrainCameras() if args.split == "train" else scene.getTestCameras()
if args.split == "test":
    (out / "renders").mkdir(exist_ok=True)
    (out / "restored").mkdir(exist_ok=True)
poses, intr = [], {}
with torch.no_grad():
    for c in cams:
        name = Path(c.image_name).stem
        o = render(c, g, pipe, bg, return_plane=True, return_depth_normal=False)
        J, A = o["render"], o["rendered_alpha"]
        D = o["plane_depth"].reshape(1, *J.shape[1:])
        np.save(out / "depth" / f"{name}.npy", D[0].float().cpu().numpy())
        if args.split == "test":
            dirs = ray_dirs(c) if (medium is not None and medium.mode == "dir") else None
            I = medium(J, A, D, dirs) if medium is not None else J
            torchvision.utils.save_image(I.clamp(0, 1), out / "renders" / f"{name}.png")
            torchvision.utils.save_image((J / A.clamp_min(1e-3)).clamp(0, 1), out / "restored" / f"{name}.png")
        w2c = c.world_view_transform.T.cpu().numpy().astype(np.float64)
        qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        t = w2c[:3, 3]
        poses.append(f"{name} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]}")
        W, H = c.image_width, c.image_height
        intr[name] = {"width": W, "height": H, "fx": W / (2 * math.tan(c.FoVx / 2)),
                      "fy": H / (2 * math.tan(c.FoVy / 2)), "cx": W / 2, "cy": H / 2}
    if medium is not None and medium.mode == "global":
        sa, sb, binf = medium.params()
        (out / "medium.json").write_text(json.dumps({"sigma_a": sa.flatten().tolist(), "sigma_b": sb.flatten().tolist(),
                                                     "B_inf": binf.flatten().tolist(), "linear": medium.linear, "iteration": it}, indent=1))
(out / "poses.txt").write_text("\n".join(poses) + "\n")
(out / "intrinsics.json").write_text(json.dumps(intr, indent=1))
print(f"uwpgsr {args.split}: {len(cams)} 张 -> {out}")
