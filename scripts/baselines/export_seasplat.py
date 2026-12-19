"""T003：SeaSplat 模型在测试视角导出渲染图、复原图、期望深度、介质参数，并测 FPS。

在 uwgs-ss 环境、external/seasplat 目录下运行：
    python /shares2/mingde/ip/scripts/baselines/export_seasplat.py -m <model_path>

输出（<model_path>/ 下）：
- renders/<name>.png   带水完整渲染 clamp(J·A + B)，与 SeaSplat 自己 render_uw.render_set 的 with_water 计算完全相同
- restored/<name>.png  去水复原图 J（3DGS 部分的渲染）
- depth/<name>.npy     期望深度 Σw z / Σw（COLMAP 单位，未归一化；定义同 export_depth_3dgs.py）
- medium.json          学到的介质参数（注意：SeaSplat 的介质模型作用在“逐图 min-max 归一化后的深度”上，系数单位是归一化深度）
- efficiency.json      fps（含 3DGS 渲染 + 深度渲染 + 介质模型，与其论文的计时口径一致）、num_gaussians
"""

import os
import sys
import json
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SS = Path(os.environ.get("SS_DIR", ROOT / "external" / "seasplat"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SS))

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torchvision                                               # noqa: E402
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render, render_depth  # noqa: E402
from scene import Scene                                          # noqa: E402
from deepseecolor.models import AttenuateNetV3, BackscatterNetV2  # noqa: E402

from eval.efficiency import measure_fps, save_efficiency         # noqa: E402


def norm_depth(depth_image):
    """照抄 render_uw.render_set：nan/inf 填最大值后逐图 min-max 归一化。"""
    bad = torch.logical_or(torch.isnan(depth_image), torch.isinf(depth_image))
    if torch.any(bad):
        valid = depth_image[~bad]
        m = 100.0 if len(valid) == 0 else torch.max(valid).item()
        depth_image = torch.nan_to_num(depth_image, m, m)
    if depth_image.min() != depth_image.max():
        return (depth_image - depth_image.min()) / (depth_image.max() - depth_image.min())
    return depth_image / depth_image.max()


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--fps_repeats", default=5, type=int)
    args = get_combined_args(parser)
    ds, pp = model.extract(args), pipeline.extract(args)
    mp = Path(ds.model_path)
    for d in ["renders", "restored", "depth"]:
        (mp / d).mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        g = GaussianModel(ds.sh_degree)
        scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
        it = scene.loaded_iter
        at = AttenuateNetV3(scale=5.0); at.load_state_dict(torch.load(mp / f"attenuate_{it}.pth")); at.cuda().eval()
        bs = BackscatterNetV2(use_residual=False, scale=5.0); bs.load_state_dict(torch.load(mp / f"backscatter_{it}.pth")); bs.cuda().eval()
        bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
        views = scene.getTestCameras()

        def full(v):
            pkg = render(v, g, pp, bg)
            J, alpha = pkg["render"], pkg["alpha"]
            num = render_depth(v, g, pp, bg)["render"][0].unsqueeze(0)
            raw = num / alpha
            dn = norm_depth(raw)[None]
            A, B = at(dn), bs(dn)
            I = torch.clamp(J[None] * A + B, 0.0, 1.0)[0]
            return I, J, raw, alpha

        for v in views:
            I, J, raw, alpha = full(v)
            name = Path(v.image_name).stem
            torchvision.utils.save_image(I, mp / "renders" / f"{name}.png")
            torchvision.utils.save_image(J, mp / "restored" / f"{name}.png")
            d = raw[0]
            ok = (alpha[0] > 0) & torch.isfinite(d)
            d = torch.where(ok, d, d[ok].max() if ok.any() else torch.zeros_like(d))
            np.save(mp / "depth" / f"{name}.npy", d.cpu().numpy().astype(np.float32))
        fps = measure_fps(lambda v: full(v), views, warmup=10, repeats=args.fps_repeats)
        medium = {
            "method": "seasplat",
            "iteration": it,
            "model": "I = J·exp(-β_d·z̃) + B∞·(1-exp(-β_b·z̃))，z̃ 为逐图 min-max 归一化的渲染深度（全局常数，不随方向变化）",
            "beta_d_attenuation_rgb": torch.clamp(at.attenuation_conv_params.flatten(), 0).tolist(),
            "beta_b_backscatter_rgb": torch.clamp(bs.backscatter_conv_params.flatten(), 0).tolist(),
            "B_inf_rgb": torch.sigmoid(bs.B_inf.flatten()).tolist(),
            "depth_unit": "per-image min-max normalized depth",
        }
        (mp / "medium.json").write_text(json.dumps(medium, indent=2, ensure_ascii=False))
    save_efficiency(mp, fps=fps, num_gaussians=int(g.get_xyz.shape[0]))
    print(f"{len(views)} 张；fps={fps:.1f}；num_gaussians={g.get_xyz.shape[0]}")


if __name__ == "__main__":
    main()
