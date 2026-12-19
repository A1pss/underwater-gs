"""T003：用 COLMAP 稀疏点粗查渲染深度的尺度（不是几何指标，SeaThru-NeRF 没有深度真值）。

对每个测试视角，取该图在 COLMAP 模型中观测到的 3D 点，算其相机坐标 z（参考深度），
在对应像素处读渲染深度，统计 ratio = D_render / z_colmap 的中位数，以及 |ratio-1| < 0.1 的比例。
注意：测试视角本身参与了官方 COLMAP 重建，这些点只用作尺度和明显漂浮物的参考。
在 uwgs-ws 环境运行（用 nerfstudio 的 COLMAP 读取函数）：
    python scripts/baselines/sparse_depth_check.py --out results/T003/sparse_depth_check.csv
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from nerfstudio.data.utils import colmap_parsing_utils as cu

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", ROOT / "data"))
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))
SCENES = ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]
METHODS = ["3dgs", "water_splatting", "seasplat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/T003/sparse_depth_check.csv"))
    a = ap.parse_args()
    rows = []
    for s in SCENES:
        g = DATA / "processed/seathru_nerf" / s
        ims = cu.read_images_binary(g / "sparse/0/images.bin")
        pts = cu.read_points3D_binary(g / "sparse/0/points3D.bin")
        by_name = {Path(i.name).stem: i for i in ims.values()}
        test = [Path(n).stem for n in json.load(open(g / "split.json"))["test"]]
        for m in METHODS:
            ratios = []
            for n in test:
                f = OUT / "T003/seathru_nerf" / s / m / "depth" / f"{n}.npy"
                if not f.exists():
                    break
                D = np.load(f)
                im = by_name[n]
                ok = im.point3D_ids != -1
                X = np.array([pts[p].xyz for p in im.point3D_ids[ok]])
                z = (X @ cu.qvec2rotmat(im.qvec).T + im.tvec)[:, 2]
                uv = np.floor(im.xys[ok]).astype(int)
                inb = (uv[:, 0] >= 0) & (uv[:, 0] < D.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < D.shape[0]) & (z > 0)
                ratios.append(D[uv[inb, 1], uv[inb, 0]] / z[inb])
            else:
                r = np.concatenate(ratios)
                rows.append({"scene": s, "method": m, "num_points": len(r),
                             "median_ratio": round(float(np.median(r)), 4),
                             "within_10pct": round(float(np.mean(np.abs(r - 1) < 0.1)), 4)})
                print(rows[-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
