"""与 3DGS 官方 metrics.py 交叉核对（T006 验收）。

对 3DGS render.py 输出的 test/ours_<iter>/{renders,gt}，分别用
  (1) 3DGS 官方的 psnr / ssim / lpipsPyTorch（原样调用，输入 [0,1]）
  (2) 3DGS 官方 lpipsPyTorch，但输入映射到 [-1,1]
  (3) 本仓库 eval.render_metrics
计算，打印逐项差值并写 JSON。

    python scripts/eval/crosscheck_3dgs.py -m $UWGS_OUT/T006/seathru_nerf/Curasao/3dgs_check --out results/T006/crosscheck_3dgs.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GS = ROOT / "external" / "gaussian-splatting"
sys.path.insert(0, str(GS))

from utils.loss_utils import ssim as gs_ssim          # noqa: E402
from utils.image_utils import psnr as gs_psnr         # noqa: E402
from lpipsPyTorch import lpips as gs_lpips            # noqa: E402
import torchvision.transforms.functional as tf        # noqa: E402
from PIL import Image                                 # noqa: E402

from eval import render_metrics as rm                 # noqa: E402


def official(renders_dir, gt_dir):
    """照搬 3DGS metrics.py 的读图与计算方式。"""
    out = {}
    for fname in sorted(p.name for p in renders_dir.iterdir()):
        r = tf.to_tensor(Image.open(renders_dir / fname)).unsqueeze(0)[:, :3].cuda()
        g = tf.to_tensor(Image.open(gt_dir / fname)).unsqueeze(0)[:, :3].cuda()
        with torch.no_grad():
            out[Path(fname).stem] = {
                "psnr": gs_psnr(r, g).item(),
                "ssim": gs_ssim(r, g).item(),
                "lpips_vgg_3dgs_raw": gs_lpips(r, g, net_type="vgg").item(),
                "lpips_vgg_3dgs_pm1": gs_lpips(r * 2 - 1, g * 2 - 1, net_type="vgg").item(),
                "lpips_alex_3dgs_pm1": gs_lpips(r * 2 - 1, g * 2 - 1, net_type="alex").item(),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True, nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report = {}
    for m in a.model:
        m = Path(m)
        test = sorted((m / "test").iterdir())[-1]
        rd, gd = test / "renders", test / "gt"
        off = official(rd, gd)
        mean, ours = rm.evaluate_pairs(rm.pair_images(rd, gd), "cuda", progress=False)
        keys = sorted(off)
        def avg(d, k):
            return float(np.mean([d[n][k] for n in keys]))
        row = {
            "num_views": len(keys),
            "resolution": list(Image.open(rd / sorted(p.name for p in rd.iterdir())[0]).size),
            "psnr_ours": avg(ours, "psnr"), "psnr_3dgs": avg(off, "psnr"),
            "ssim_ours": avg(ours, "ssim"), "ssim_3dgs": avg(off, "ssim"),
            "lpips_vgg_ours": avg(ours, "lpips_vgg"),
            "lpips_vgg_3dgs_raw": avg(off, "lpips_vgg_3dgs_raw"),
            "lpips_vgg_3dgs_pm1": avg(off, "lpips_vgg_3dgs_pm1"),
            "lpips_alex_ours": avg(ours, "lpips_alex"),
            "lpips_alex_3dgs_pm1": avg(off, "lpips_alex_3dgs_pm1"),
            "max_abs_diff_per_view": {
                k: max(abs(ours[n][k] - off[n][k]) for n in keys) for k in ("psnr", "ssim")
            },
        }
        row["max_abs_diff_per_view"]["lpips_vgg_vs_pm1"] = max(abs(ours[n]["lpips_vgg"] - off[n]["lpips_vgg_3dgs_pm1"]) for n in keys)
        row["max_abs_diff_per_view"]["lpips_alex_vs_pm1"] = max(abs(ours[n]["lpips_alex"] - off[n]["lpips_alex_3dgs_pm1"]) for n in keys)
        report[str(m.relative_to(m.parents[3]))] = row
        print(m, json.dumps(row, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
