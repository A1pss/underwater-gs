"""T005：SeaThru-NeRF 上无介质建模的方法在水体区域产生的伪几何，对比 WaterSplatting。

每个场景两行：第 1 行 真值 | 3DGS | 2DGS | PGSR | WaterSplatting 的测试视角渲染图；
第 2 行（空）| 四个方法的渲染深度（turbo_r，近红远蓝，四者合并后的 2%–98% 分位作为共同色标）。
深度：3DGS、WaterSplatting 为 T003 导出的期望深度；2DGS 为 surf_depth（中值深度）；PGSR 为 plane_depth（均由
scripts/bench/export_gs.py 导出到 <run>/export_test/）。单位都是 COLMAP 单位。
另输出 results/T005/floaters.csv：每个方法测试视角上“深度小于 WaterSplatting 同像素深度一半”的像素比例
（粗略度量水体中被当成近处表面的部分）。

    python scripts/baselines/make_fig_t005.py [--scenes Curasao IUI3-RedSea] [--width 300]
"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", ROOT / "data")) / "processed/seathru_nerf"
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))


def paths(scene, m, name):
    if m == "3dgs":
        r = OUT / "T003/seathru_nerf" / scene / "3dgs"
        return r / "renders" / f"{name}.png", r / "depth" / f"{name}.npy"
    if m == "water_splatting":
        r = OUT / "T003/seathru_nerf" / scene / "water_splatting"
        return r / "renders" / f"{name}.png", r / "depth" / f"{name}.npy"
    r = OUT / "T005/seathru_nerf" / scene / m / "export_test"
    return r / "renders" / f"{name}.png", r / "depth" / f"{name}.npy"


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(text) + 8, 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["Curasao", "IUI3-RedSea"])
    ap.add_argument("--width", type=int, default=300)
    a = ap.parse_args()
    methods = [("3dgs", "3DGS"), ("2dgs", "2DGS"), ("pgsr", "PGSR"), ("water_splatting", "WaterSplatting")]
    cmap = matplotlib.colormaps["turbo_r"]
    rows_img, stats = [], []
    for sc in a.scenes:
        import json
        test = json.loads((DATA / sc / "split.json").read_text())["test"]
        names = [Path(n).stem for n in test]
        n0 = names[0]
        gt = Image.open(DATA / sc / "images" / test[0]).convert("RGB")
        w = a.width
        h = round(gt.height * w / gt.width)
        r1 = [label(gt.resize((w, h), Image.BICUBIC), "GT")]
        depths = {}
        for m, lab in methods:
            rp, dp = paths(sc, m, n0)
            r1.append(label(Image.open(rp).convert("RGB").resize((w, h), Image.BICUBIC), lab))
            depths[m] = np.load(dp)
        allv = np.concatenate([np.asarray(Image.fromarray(d).resize((w, h), Image.NEAREST)).ravel() for d in depths.values()])
        allv = allv[np.isfinite(allv) & (allv > 0)]
        lo, hi = np.percentile(allv, [2, 98])
        r2 = [Image.new("RGB", (w, h), (255, 255, 255))]
        for m, lab in methods:
            d = np.asarray(Image.fromarray(depths[m]).resize((w, h), Image.NEAREST))
            c = (cmap(np.clip((d - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
            r2.append(label(Image.fromarray(c), f"{lab} depth"))
        rows_img += [r1, r2]
        # 伪几何比例（全部测试视角）
        for m, lab in methods:
            fr = []
            for n in names:
                ref = np.load(paths(sc, "water_splatting", n)[1])
                d = np.load(paths(sc, m, n)[1])
                if d.shape != ref.shape:
                    d = np.asarray(Image.fromarray(d).resize((ref.shape[1], ref.shape[0]), Image.NEAREST))
                ok = np.isfinite(d) & (d > 0)
                fr.append(float(((d < 0.5 * ref) & ok).mean()))
            stats.append({"scene": sc, "method": m, "near_frac_vs_ws": np.mean(fr), "views": len(names)})
    W = len(rows_img[0]) * (a.width + 2)
    H = sum(r[0].height + 2 for r in rows_img)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    y = 0
    for r in rows_img:
        for j, im in enumerate(r):
            canvas.paste(im, (j * (a.width + 2), y))
        y += r[0].height + 2
    out = ROOT / "reports/figs/T005_floaters.jpg"
    canvas.save(out, quality=92)
    print(f"-> {out}")
    p = ROOT / "results/T005/floaters.csv"
    with open(p, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(stats[0]))
        wr.writeheader()
        for s in stats:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in s.items()})
    print(f"-> {p}")


if __name__ == "__main__":
    main()
