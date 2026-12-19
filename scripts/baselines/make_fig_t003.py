"""T003：每个场景挑第一个测试视角，把 GT 与三个方法的渲染图、深度图、复原图拼成一张小图 reports/figs/T003_<scene>.jpg。

第 1 行：真值 | 3DGS | WaterSplatting | SeaSplat（带水完整渲染）
第 2 行：（空）| 三个方法的期望深度（同一场景共用色标范围：三者合并后的 2%–98% 分位，turbo，近处红远处蓝）
第 3 行：（空）| （空）| WaterSplatting 复原图 | SeaSplat 复原图
    python scripts/baselines/make_fig_t003.py [--scenes ...] [--width 400]
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", ROOT / "data"))
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))
METHODS = [("3dgs", "3DGS"), ("water_splatting", "WaterSplatting"), ("seasplat", "SeaSplat")]


def tile(img, w, label):
    h = round(img.height * w / img.width)
    img = img.convert("RGB").resize((w, h), Image.BICUBIC)
    if label:
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 8 * len(label) + 8, 18], fill=(0, 0, 0))
        d.text((4, 3), label, fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"])
    ap.add_argument("--width", type=int, default=400)
    a = ap.parse_args()
    cmap = matplotlib.colormaps["turbo_r"]
    for s in a.scenes:
        gt_dir = DATA / "processed/seathru_nerf" / s
        name = Path(json.load(open(gt_dir / "split.json"))["test"][0]).stem
        base = OUT / "T003/seathru_nerf" / s
        depths = {m: np.load(base / m / "depth" / f"{name}.npy") for m, _ in METHODS}
        allv = np.concatenate([d.ravel() for d in depths.values()])
        lo, hi = np.percentile(allv, 2), np.percentile(allv, 98)
        gt = Image.open(next((gt_dir / "images").glob(name + ".*")))
        w = a.width
        h = round(gt.height * w / gt.width)
        blank = Image.new("RGB", (w, h), (255, 255, 255))
        rows = [[tile(gt, w, f"GT {name}")], [blank], [blank, blank]]
        for m, lab in METHODS:
            rows[0].append(tile(Image.open(base / m / "renders" / f"{name}.png"), w, lab))
            dn = np.clip((depths[m] - lo) / (hi - lo + 1e-8), 0, 1)
            rows[1].append(tile(Image.fromarray((cmap(dn)[..., :3] * 255).astype(np.uint8)), w, lab + " depth"))
            if (base / m / "restored").exists():
                rows[2].append(tile(Image.open(base / m / "restored" / f"{name}.png"), w, lab + " restored"))
        canvas = Image.new("RGB", (4 * w, 3 * h), (255, 255, 255))
        for r, row in enumerate(rows):
            for c, t in enumerate(row):
                canvas.paste(t, (c * w, r * h))
        p = ROOT / "reports/figs" / f"T003_{s}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(p, quality=85)
        print(p, f"{p.stat().st_size / 1024:.0f} KB", f"depth range [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
