"""T003：3DGS 模型在测试视角导出期望深度到 <model>/depth/<name>.npy。

深度定义（三个方法统一）：相机坐标系 z 的 alpha 加权期望，D = Σ w_i z_i / Σ w_i，
w_i 为 alpha 合成权重；Σ w_i = 0 的像素填该图最大深度。单位为 COLMAP 坐标（无度量尺度），float32，形状 (H, W)。
实现：把每个高斯的 z 作为颜色（override_color）渲染一次得 Σ w_i z_i，再以全 1 颜色渲染得 Σ w_i。
3DGS 的 render() 会把输出 clamp 到 [0,1]，所以 z 先除以 max(z) 再渲染、渲染后乘回。
（3DGS 光栅化器自带的 depth 输出是逆深度，不直接用。）

    cd external/gaussian-splatting
    python /shares2/mingde/ip/scripts/baselines/export_depth_3dgs.py -m <model_path>
"""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GS = Path(os.environ.get("GS_DIR", ROOT / "external" / "gaussian-splatting"))
sys.path.insert(0, str(GS))

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render              # noqa: E402
from scene import Scene                                          # noqa: E402


def expected_depth(view, g, pp, render_fn=render):
    bg = torch.zeros(3, device="cuda")
    xyz = g.get_xyz
    w2c = view.world_view_transform.T  # 4x4，行主序转置后为 w2c
    z = (xyz @ w2c[:3, :3].T + w2c[:3, 3])[:, 2:3]
    zmax = z.max().clamp_min(1e-8)
    num = render_fn(view, g, pp, bg, override_color=(z.clamp_min(0) / zmax).repeat(1, 3))["render"][0] * zmax
    acc = render_fn(view, g, pp, bg, override_color=torch.ones_like(xyz))["render"][0]
    d = torch.where(acc > 0, num / acc.clamp_min(1e-8), torch.zeros_like(num))
    d = torch.where(acc > 0, d, d.max())
    return d, acc


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    args = get_combined_args(parser)
    ds, pp = model.extract(args), pipeline.extract(args)
    out = Path(ds.model_path) / "depth"
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        g = GaussianModel(ds.sh_degree)
        scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
        for v in scene.getTestCameras():
            d, _ = expected_depth(v, g, pp)
            np.save(out / f"{Path(v.image_name).stem}.npy", d.cpu().numpy().astype(np.float32))
    print(f"深度 -> {out}")


if __name__ == "__main__":
    main()
