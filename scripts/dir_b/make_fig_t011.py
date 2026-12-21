"""T011：SeaThru-NeRF 上 UW-PGSR 与 PGSR、WaterSplatting 的对比图 + 伪几何比例。

每个场景两行：第 1 行 真值 | PGSR | UW-PGSR B1 | UW-PGSR <variant> | WaterSplatting 的测试视角渲染（带水）；
第 2 行（空）| 四者的渲染深度（turbo_r，近红远蓝，四者合并的 2%–98% 分位作共同色标）。
复原图 J/A 在 A 很小的水体像素上数值不稳，不放进图里。
伪几何比例口径与 T005 相同（scripts/baselines/make_fig_t005.py）：测试视角上深度小于 WaterSplatting 同像素深度一半的像素比例。
输出 reports/figs/T011_seathru.jpg、results/T011/floaters.csv。

    python scripts/dir_b/make_fig_t011.py [--scenes Curasao IUI3-RedSea JapaneseGradens-RedSea Panama] [--variant B6] [--stat-variants B1 B0p B5 B6]
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/baselines"))
from make_fig_t005 import DATA, OUT, label, paths  # noqa: E402


def uw_paths(scene, var, name, kind="renders"):
    r = OUT / "T011" / scene / var / "test"
    return r / kind / f"{name}.png", r / "depth" / f"{name}.npy"


def near_frac(d, ref):
    """返回 (全图伪几何比例, 水体区域假表面比例)。
    全图：深度小于 WaterSplatting 同像素深度一半的像素占全图的比例（T005 口径）。
    水体区域：WaterSplatting 深度大于该图中值 2 倍的像素视为开阔水体，其中深度小于 WaterSplatting 一半的比例
    （前者会漏掉“在中等距离立一堵墙”的情况，后者专门看水体里有没有假表面）。"""
    if d.shape != ref.shape:
        d = np.asarray(Image.fromarray(d).resize((ref.shape[1], ref.shape[0]), Image.NEAREST))
    ok = np.isfinite(d) & (d > 0)
    near = (d < 0.5 * ref) & ok
    water = ref > 2 * np.median(ref)
    return float(near.mean()), float((near & water).sum() / max(water.sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"])
    ap.add_argument("--variant", default="B6", help="画图用的变体")
    ap.add_argument("--stat-variants", nargs="+", default=["B1", "B0p", "B5", "B6"], help="算伪几何比例的变体")
    ap.add_argument("--width", type=int, default=300)
    a = ap.parse_args()
    cmap = matplotlib.colormaps["turbo_r"]
    rows_img, stats = [], []
    for sc in a.scenes:
        if not (OUT / "T011" / sc / a.variant / "test/depth").is_dir():
            print(f"跳过 {sc}：没有导出"); continue
        test = json.loads((DATA / sc / "split.json").read_text())["test"]
        names = [Path(n).stem for n in test]
        n0 = names[0]
        gt = Image.open(DATA / sc / "images" / test[0]).convert("RGB")
        w = a.width; h = round(gt.height * w / gt.width)
        rs = lambda p: Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC)
        r1 = [label(gt.resize((w, h), Image.BICUBIC), "GT"),
              label(rs(paths(sc, "pgsr", n0)[0]), "PGSR"),
              label(rs(uw_paths(sc, "B1", n0)[0]), "UW-PGSR B1"),
              label(rs(uw_paths(sc, a.variant, n0)[0]), f"UW-PGSR {a.variant}"),
              label(rs(paths(sc, "water_splatting", n0)[0]), "WaterSplatting")]
        depths = {"PGSR": np.load(paths(sc, "pgsr", n0)[1]), "UW-PGSR B1": np.load(uw_paths(sc, "B1", n0)[1]),
                  f"UW-PGSR {a.variant}": np.load(uw_paths(sc, a.variant, n0)[1]),
                  "WaterSplatting": np.load(paths(sc, "water_splatting", n0)[1])}
        rz = {k: np.asarray(Image.fromarray(v.astype(np.float32)).resize((w, h), Image.NEAREST)) for k, v in depths.items()}
        allv = np.concatenate([v.ravel() for v in rz.values()]); allv = allv[np.isfinite(allv) & (allv > 0)]
        lo, hi = np.percentile(allv, [2, 98])
        r2 = [Image.new("RGB", (w, h), (255, 255, 255))]
        for k in rz:
            r2.append(label(Image.fromarray((cmap(np.clip((rz[k] - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)), f"{k} depth"))
        rows_img += [r1, r2]
        gets = [("pgsr", lambda n: np.load(paths(sc, "pgsr", n)[1]))]
        for v in a.stat_variants:
            if (OUT / "T011" / sc / v / "test/depth").is_dir():
                gets.append(("uwpgsr_" + v, lambda n, v=v: np.load(uw_paths(sc, v, n)[1])))
        for m, get in gets:
            fr = np.array([near_frac(get(n).astype(np.float32), np.load(paths(sc, "water_splatting", n)[1])) for n in names])
            stats.append({"scene": sc, "method": m, "near_frac_vs_ws": fr[:, 0].mean(), "water_fake_surface": fr[:, 1].mean(),
                          "views": len(names)})
    W = 5 * (a.width + 2); H = sum(r[0].height + 2 for r in rows_img)
    canvas = Image.new("RGB", (W, H), (255, 255, 255)); y = 0
    for r in rows_img:
        for j, im in enumerate(r):
            canvas.paste(im, (j * (a.width + 2), y))
        y += r[0].height + 2
    out = ROOT / "reports/figs/T011_seathru.jpg"; canvas.save(out, quality=92); print(f"-> {out}")
    p = ROOT / "results/T011/floaters.csv"; p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(stats[0])); wr.writeheader()
        for s in stats:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in s.items()})
    print(open(p).read())


if __name__ == "__main__":
    main()
