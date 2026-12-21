"""T012：3DGS / 2DGS / PGSR / UW-PGSR 的测试视角渲染 FPS 与高斯数量（docs/metrics.md 第 4 节口径）。

在对应仓库目录下、uwgs-gs 环境运行（PYTHONPATH=仓库根目录）：
    cd external/<gaussian-splatting|2d-gaussian-splatting|PGSR>
    python /shares2/mingde/ip/scripts/bench/fps_gs.py --kind <3dgs|2dgs|pgsr|uwpgsr> -m <模型> [--repeats 3]

只计 RGB 图像的前向渲染（不写盘）：PGSR 关掉平面深度输出；UW-PGSR 需要平面深度和 α 算介质项，
计入介质合成。结果合并进 <模型>/efficiency.json 的 fps、num_gaussians 字段。
"""
import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from scene import Scene  # noqa: E402

from eval.efficiency import measure_fps  # noqa: E402

p = ArgumentParser()
model = ModelParams(p, sentinel=True)
pipeline = PipelineParams(p)
p.add_argument("--iteration", default=-1, type=int)
p.add_argument("--kind", required=True, choices=["3dgs", "2dgs", "pgsr", "uwpgsr"])
p.add_argument("--repeats", type=int, default=3)
args = get_combined_args(p)
ds, pipe = model.extract(args), pipeline.extract(args)
if args.kind == "uwpgsr":
    from scene import GaussianModel  # noqa: E402
    from uwgs_b.medium import Medium  # noqa: E402
    from uwgs_b.pgsr_render import render  # noqa: E402
else:
    from gaussian_renderer import GaussianModel, render  # noqa: E402
g = GaussianModel(ds.sh_degree)
scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
bg = torch.zeros(3, device="cuda")
cams = scene.getTestCameras()
medium = None
if args.kind == "uwpgsr":
    mp = Path(ds.model_path) / "point_cloud" / f"iteration_{scene.loaded_iter}" / "medium.pt"
    if mp.exists():
        ck = torch.load(mp)
        medium = Medium(ck["mode"]).cuda()
        medium.load_state_dict(ck["state"])


def f(c):
    if args.kind == "pgsr":
        return render(c, g, pipe, bg, return_plane=False, return_depth_normal=False)["render"]
    if args.kind == "uwpgsr":
        o = render(c, g, pipe, bg, return_plane=medium is not None, return_depth_normal=False)
        if medium is None:
            return o["render"]
        return medium(o["render"], o["rendered_alpha"], o["plane_depth"].reshape(1, *o["render"].shape[1:]))
    return render(c, g, pipe, bg)["render"]


with torch.no_grad():
    fps = measure_fps(f, cams, warmup=10, repeats=args.repeats)
n = int(g.get_xyz.shape[0])
ef = Path(ds.model_path) / "efficiency.json"
d = json.loads(ef.read_text()) if ef.exists() else {}
d.update({"fps": fps, "num_gaussians": n, "fps_views": len(cams), "fps_resolution": [cams[0].image_width, cams[0].image_height]})
ef.write_text(json.dumps(d, indent=1))
print(f"{args.kind}: {fps:.1f} FPS, {n} 个高斯, {len(cams)} 视角 × {args.repeats}")
