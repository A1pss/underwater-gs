"""3DGS 系模型：按原文件名导出测试视角渲染图到 <model>/renders/，并测渲染 FPS 写入 efficiency.json。

3DGS 官方 render.py 把图存成 00000.png，统一评测脚本按文件名配对，所以这里按 view.image_name 另存一份。
FPS 用 eval.efficiency.measure_fps：预热 10 帧后，对全部测试视角计时（不含存图）。

    cd external/gaussian-splatting
    python /shares2/mingde/ip/scripts/eval/render_3dgs.py -m <model_path> [--iteration -1] [--fps_repeats 5]
"""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GS = Path(os.environ.get("GS_DIR", ROOT / "external" / "gaussian-splatting"))
sys.path.insert(0, str(GS))

import torch                                                     # noqa: E402
import torchvision                                               # noqa: E402
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render              # noqa: E402
from scene import Scene                                          # noqa: E402

from eval.efficiency import measure_fps, save_efficiency         # noqa: E402

try:
    from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401
    SEPARATE_SH = True
except Exception:
    SEPARATE_SH = False


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--fps_repeats", default=5, type=int)
    parser.add_argument("--out_subdir", default="renders")
    args = get_combined_args(parser)
    ds, pp = model.extract(args), pipeline.extract(args)
    with torch.no_grad():
        g = GaussianModel(ds.sh_degree)
        scene = Scene(ds, g, load_iteration=args.iteration, shuffle=False)
        bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
        views = scene.getTestCameras()

        def r(v):
            return render(v, g, pp, bg, use_trained_exp=ds.train_test_exp, separate_sh=SEPARATE_SH)["render"]

        out = Path(ds.model_path) / args.out_subdir
        out.mkdir(parents=True, exist_ok=True)
        for v in views:
            img = r(v)
            if ds.train_test_exp:
                img = img[..., img.shape[-1] // 2:]
            torchvision.utils.save_image(img, out / f"{Path(v.image_name).stem}.png")
        fps = measure_fps(r, views, warmup=10, repeats=args.fps_repeats)
    n = g.get_xyz.shape[0]
    save_efficiency(ds.model_path, fps=fps, num_gaussians=int(n))
    print(f"{len(views)} 张 -> {out}；fps={fps:.1f}；num_gaussians={n}")


if __name__ == "__main__":
    main()
