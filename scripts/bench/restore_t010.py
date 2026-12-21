"""T010 第 5 项：介质型方法的复原质量（去水后对比无水原图）。

对 WaterSplatting（ws）、uwgs-a2（a2）与 T011 的 UW-PGSR 变体，在测试视角上把 <run>/test/restored/<name>.png
与无水原图 processed/dtu/<scan>/images/<name>.png（RGB 部分，面积平均缩到渲染分辨率）比较，
只在物体掩膜（原图 alpha > 127）内算 PSNR。另给出“不复原”的参照：带水真值图对无水原图的 PSNR。
UW-PGSR 的复原图是 J / A（A 为累计不透明度），掩膜内 A ≈ 1。
输出 results/T010/restore.csv（逐运行）与终端上的方法 × 档位均值。

    python scripts/bench/restore_t010.py
"""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", ROOT / "data")) / "processed"
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))
SCANS, LEVELS = [24, 37, 63, 105, 114], [0, 1, 2, 3]
RUNS = [("ws", "T010", "ws"), ("a2", "T010", "a2"), ("uwpgsr_B1", "T011", "B1"),
        ("uwpgsr_B4t", "T011", "B4t"), ("uwpgsr_B6", "T011", "B6")]


def load(p, size=None):
    im = Image.open(p)
    rgb = im.convert("RGB")
    if size and rgb.size != size:
        rgb = rgb.resize(size, Image.BOX)
    return np.asarray(rgb, dtype=np.float64) / 255.0, im


def psnr(a, b, m):
    mse = ((a - b) ** 2)[m].mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def main():
    rows = []
    for sc in SCANS:
        for lv in LEVELS:
            scene = f"scan{sc}_L{lv}"
            test = json.loads((DATA / "dtu_water" / scene / "split.json").read_text())["test"]
            for meth, task, sub in [("none", None, None)] + RUNS:
                d = OUT / task / scene / sub / "test/restored" if task else None
                if d is not None and not d.is_dir():
                    continue
                vals = []
                for n in test:
                    clear_p = DATA / "dtu" / f"scan{sc}" / "images" / n
                    if d is None:
                        wet, _ = load(DATA / "dtu_water" / scene / "images" / n)
                        size = (wet.shape[1], wet.shape[0])
                        pred = wet
                    else:
                        pred, _ = load(d / n)
                        size = (pred.shape[1], pred.shape[0])
                    clear, raw = load(clear_p, size)
                    alpha = np.asarray(raw.split()[-1].resize(size, Image.NEAREST)) > 127
                    vals.append(psnr(pred, clear, alpha))
                rows.append({"scan": sc, "level": lv, "method": meth, "restore_psnr_masked": float(np.mean(vals)), "views": len(vals)})
    p = ROOT / "results/T010/restore.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {p}")
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], r["level"])].append(r["restore_psnr_masked"])
    for meth in ["none"] + [m for m, _, _ in RUNS]:
        print(meth, " ".join(f"L{lv}:{np.mean(g[(meth, lv)]):.2f}(n={len(g[(meth, lv)])})" for lv in LEVELS if g[(meth, lv)]))


if __name__ == "__main__":
    main()
