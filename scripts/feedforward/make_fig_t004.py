#!/usr/bin/env python3
"""T004 报告小图：
1) reports/figs/T004_sotrue_auc.png：SOTRUE 各浊度档 AUC@30（左：原图；右：对比度增强后），COLMAP 为对照；
2) reports/figs/T004_sotrue_enh.jpg：turbid3 同一帧原图与增强图。
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib import font_manager

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "reports" / "figs"
for _f in Path("/usr/share/fonts/opentype/noto").glob("NotoSansCJK-Regular.ttc"):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COLORS = {"colmap": "#257de0", "vggt": "#f47230", "wat3r": "#00b894", "da3": "#f2a600"}
LABELS = {"colmap": "COLMAP", "vggt": "VGGT", "wat3r": "Wat3R", "da3": "DA3"}
TEXT, GRID = "#333333", "#e5e5e5"

rows = list(csv.DictReader(open(REPO / "results/T004/sotrue_pose.csv", encoding="utf-8")))


def series(model, frames):
    pts = sorted((float(r["ntu"]), float(r["auc30"]) if r.get("auc30") else 0.0)
                 for r in rows if r["model"] == model and r["frames"] == frames)
    return [p[0] for p in pts], [p[1] for p in pts]


fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, dpi=150)
for ax, frames, title in ((axes[0], "stride2", "原图"), (axes[1], "stride2_enh", "对比度增强后")):
    cx, cy = series("colmap", "all")
    ax.plot(cx, cy, color=COLORS["colmap"], lw=2, marker="o", ms=5, label=LABELS["colmap"])
    for m in ("vggt", "wat3r", "da3"):
        x, y = series(m, frames)
        if not x:
            continue
        if frames == "stride2_enh":  # 增强实验不含清水档，接上原图的 0 NTU 点
            x0, y0 = series(m, "stride2")
            x, y = [x0[0]] + x, [y0[0]] + y
        ax.plot(x, y, color=COLORS[m], lw=2, marker="o", ms=5, label=LABELS[m])
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.set_xlabel("实测浊度（NTU）", color=TEXT)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.set_ylim(-0.02, 1.0)
axes[0].set_ylabel("AUC@30", color=TEXT)
axes[1].legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "T004_sotrue_auc.png")
print("wrote", FIG / "T004_sotrue_auc.png")

# 原图 vs 增强图
sc = "turbid3_trial1"
raw = sorted((REPO / "data/processed/sotrue" / sc / "images").iterdir())[::2][60]
enh = REPO / "outputs/T004/enhanced/sotrue" / sc / "images" / raw.name
a, b = Image.open(raw).convert("RGB"), Image.open(enh).convert("RGB")
w, h = 640, int(640 * a.height / a.width)
canvas = Image.new("RGB", (2 * w + 8, h), "white")
canvas.paste(a.resize((w, h)), (0, 0))
canvas.paste(b.resize((w, h)), (w + 8, 0))
canvas.save(FIG / "T004_sotrue_enh.jpg", quality=85)
print("wrote", FIG / "T004_sotrue_enh.jpg")
