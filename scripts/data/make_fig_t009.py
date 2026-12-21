"""T009：DTU-Water 档位统计与对比图。

1. 每档（15 个扫描平均）：物体区域平均透射率（RGB）、物体区域 RMS 对比度（灰度标准差）及其相对 L0 的比值、
   物体区域平均颜色；
2. 同样的对比度比值在 SOTRUE 各浊度档上算一次（整幅图，相对 turbid0），用来把合成档位对到真实 NTU；
3. 对比图 reports/figs/T009_levels.jpg：两个扫描各一个视角，L0–L3 一行。
输出 results/T009/levels.csv、results/T009/sotrue_contrast.csv。

    python scripts/data/make_fig_t009.py
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", ROOT / "data")) / "processed"
RES = ROOT / "results" / "T009"
SCANS = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]


def gray(a):
    a = np.asarray(a)
    if a.ndim == 2:
        return a.astype(np.float64) / 255.0
    return a[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255.0


def grad_mag(g):
    """灰度梯度幅值（中心差分）。整幅图的 RMS 对比度在 SOTRUE 上会被人工光照的不均匀拉高，
    所以档位对应主要看局部梯度（纹理/边缘强度）。"""
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def level_stats():
    rows = []
    for L in range(4):
        tr, con, col, grd = [], [], [], []
        for s in SCANS:
            d = DATA / "dtu_water" / f"scan{s}_L{L}"
            meta = json.loads((d / "meta.json").read_text())
            tr.append(meta["mean_transmission_rgb"])
            names = sorted(p.name for p in (d / "images").glob("*.png"))[::6]
            for n in names:
                a = np.asarray(Image.open(d / "images" / n))
                m = np.asarray(Image.open(DATA / "dtu" / f"scan{s}" / "images" / n))[..., 3] > 127
                gg = gray(a)
                g = gg[m]
                con.append(g.std())
                grd.append(grad_mag(gg)[m].mean())
                col.append(a[..., :3][m].mean(0) / 255.0)
        rows.append({"level": f"L{L}", "c": json.loads((DATA / "dtu_water" / f"scan24_L{L}" / "meta.json").read_text())["c"],
                     "trans_r": np.mean([t[0] for t in tr]), "trans_g": np.mean([t[1] for t in tr]),
                     "trans_b": np.mean([t[2] for t in tr]), "rms_contrast": float(np.mean(con)),
                     "grad": float(np.mean(grd)),
                     "mean_r": float(np.mean([c[0] for c in col])), "mean_g": float(np.mean([c[1] for c in col])),
                     "mean_b": float(np.mean([c[2] for c in col]))})
    for r in rows:
        r["contrast_ratio"] = r["rms_contrast"] / rows[0]["rms_contrast"]
        r["grad_ratio"] = r["grad"] / rows[0]["grad"]
    return rows


def sotrue_stats():
    rows = []
    for k in range(6):
        d = DATA / "sotrue" / f"turbid{k}_trial1" / "images"
        if not d.exists():
            continue
        ims = sorted(d.iterdir())[::10]
        con, col, grd = [], [], []
        for p in ims:
            a = np.asarray(Image.open(p).convert("RGB"))
            con.append(gray(a).std())
            grd.append(grad_mag(gray(a)).mean())
            col.append(a.reshape(-1, 3).mean(0) / 255.0)
        rows.append({"level": f"turbid{k}", "rms_contrast": float(np.mean(con)), "grad": float(np.mean(grd)),
                     "mean_r": float(np.mean([c[0] for c in col])), "mean_g": float(np.mean([c[1] for c in col])),
                     "mean_b": float(np.mean([c[2] for c in col]))})
    for r in rows:
        r["contrast_ratio"] = r["rms_contrast"] / rows[0]["rms_contrast"]
        r["grad_ratio"] = r["grad"] / rows[0]["grad"]
    return rows


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {path}")


def figure(out, picks=((24, "0020.png"), (63, "0010.png")), w=360):
    tiles = []
    for s, n in picks:
        row = []
        for L in range(4):
            im = Image.open(DATA / "dtu_water" / f"scan{s}_L{L}" / "images" / n).convert("RGB")
            im = im.resize((w, round(im.height * w / im.width)), Image.BICUBIC)
            ImageDraw.Draw(im).rectangle([0, 0, 92, 18], fill=(0, 0, 0))
            ImageDraw.Draw(im).text((4, 3), f"scan{s} L{L}", fill=(255, 255, 255))
            row.append(im)
        tiles.append(row)
    h = tiles[0][0].height
    canvas = Image.new("RGB", (w * 4 + 6, h * len(tiles) + 2 * (len(tiles) - 1)), (255, 255, 255))
    for i, row in enumerate(tiles):
        for j, im in enumerate(row):
            canvas.paste(im, (j * (w + 2), i * (h + 2)))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    print(f"-> {out}")


if __name__ == "__main__":
    write(level_stats(), RES / "levels.csv")
    write(sotrue_stats(), RES / "sotrue_contrast.csv")
    figure(ROOT / "reports" / "figs" / "T009_levels.jpg")
