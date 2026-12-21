#!/usr/bin/env python3
"""T008 作图。

1. reports/figs/T008_ablation.png：左，各组相对 A0 的位姿对齐后测试 PSNR 变化（dB，按数据分组平均，热图）；
   右，FLSea 测试视角渲染深度 AbsRel（四段平均，含前馈先验本身作参照线）。
2. reports/figs/T008_restored.jpg：SOTRUE 2 NTU 一张测试图，A0 与 A1（介质初始化）的渲染图和去水复原图。

    python scripts/dir_a/make_fig_t008.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "T007"
_f = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _f.exists():
    font_manager.fontManager.addfont(str(_f))
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
TEXT, GRID, SURF = "#333333", "#e5e5e5", "#ffffff"

GROUPS = ["A1", "A2", "A3", "A4", "A5", "A6"]
GLAB = {"A1": "A1 介质初始化", "A2": "A2 深度·均匀", "A3": "A3 深度·置信度", "A4": "A4 深度·透射率",
        "A5": "A5 深度·置信度×透射率", "A6": "A6 完整（A1+A5）", "A0": "A0 基线"}
SUBSETS = [
    ("SeaThru-NeRF\n（4 场景）", "seathru_nerf", None),
    ("SOTRUE\n清水", "sotrue", "turbid0_trial1"),
    ("SOTRUE\n2 NTU", "sotrue", "turbid1_trial1"),
    ("SOTRUE\n6 NTU", "sotrue", "turbid2_trial1"),
    ("FLSea\n（4 段）", "flsea_vi", None),
]


def load():
    d = {}
    for r in csv.DictReader(open(REPO / "results" / "T008" / "ablation.csv", encoding="utf-8")):
        d[(r["dataset"], r["scene"], r["group"])] = r
    return d


def subset_mean(d, ds, scene, g, key):
    vals = [float(r[key]) for (a, b, c), r in d.items() if a == ds and c == g and (scene is None or b == scene) and r.get(key)]
    return np.mean(vals) if vals else np.nan


def fig_ablation(d):
    delta = np.array([[subset_mean(d, ds, sc, g, "ttpo_psnr") - subset_mean(d, ds, sc, "A0", "ttpo_psnr")
                       for (_, ds, sc) in SUBSETS] for g in GROUPS])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])  # 红 = 变差，蓝 = 变好
    lim = np.nanmax(np.abs(delta))
    ax.imshow(delta, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            v = delta[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=10, color=TEXT)
    ax.set_xticks(range(len(SUBSETS)), [s[0] for s in SUBSETS], color=TEXT, fontsize=9)
    ax.set_yticks(range(len(GROUPS)), [GLAB[g] for g in GROUPS], color=TEXT, fontsize=9)
    ax.set_title("位姿对齐后测试 PSNR 相对 A0 的变化（dB，三种子均值）", color=TEXT, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)

    # FLSea 深度
    gs = ["A0"] + GROUPS
    vals = [subset_mean(d, "flsea_vi", None, g, "depth_absrel") for g in gs]
    colors = ["#9c9c9c"] + ["#257de0"] * len(GROUPS)
    ax2.barh(range(len(gs)), vals, color=colors, height=0.62, edgecolor=SURF)
    for i, v in enumerate(vals):
        ax2.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    pri = []
    for sc in ("coral_table_loop", "sub_pier", "tiny_canyon", "u_canyon"):
        f = OUT / "data" / "flsea_vi" / sc / "da3" / "prior_depth_metrics.json"
        if f.exists():
            pri.append(json.loads(f.read_text())["test"]["depth_absrel"])
    if pri:
        ax2.axvline(np.mean(pri), color=TEXT, lw=1, ls="--")
        ax2.text(np.mean(pri), len(gs) - 0.4, f" DA3 先验本身 {np.mean(pri):.3f}", fontsize=9, color=TEXT, va="bottom")
    ax2.set_yticks(range(len(gs)), [GLAB[g] for g in gs], color=TEXT, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("FLSea 测试视角渲染深度 AbsRel（越低越好，四段平均）", color=TEXT, fontsize=9)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.tick_params(colors=TEXT)
    fig.tight_layout()
    out = REPO / "reports" / "figs" / "T008_ablation.png"
    fig.savefig(out, dpi=200, facecolor=SURF)
    print(out)


def fig_restored():
    sc = OUT / "sotrue" / "turbid1_trial1"
    a0, a1 = sc / "uwgsa_da3" / "ttpo", sc / "a2m_da3" / "ttpo"
    names = sorted(p.name for p in (a0 / "renders").glob("*.png"))
    if not names or not (a1 / "renders").exists():
        return
    n = names[len(names) // 2]
    gt = Image.open(OUT / "data" / "sotrue" / "turbid1_trial1" / "da3" / "images_2" / n).convert("RGB")
    tiles = [gt, Image.open(a0 / "renders" / n), Image.open(a0 / "restored" / n),
             Image.open(a1 / "renders" / n), Image.open(a1 / "restored" / n)]
    labs = ["实拍（2 NTU）", "A0 渲染", "A0 去水复原", "A1 渲染", "A1 去水复原"]
    w, h = tiles[0].size
    sc_ = 480 / w
    tiles = [t.convert("RGB").resize((int(w * sc_), int(h * sc_))) for t in tiles]
    fig, axes = plt.subplots(1, 5, figsize=(16, 2.6))
    for ax, t, lab in zip(axes, tiles, labs):
        ax.imshow(t)
        ax.set_title(lab, fontsize=10, color=TEXT)
        ax.axis("off")
    fig.tight_layout()
    out = REPO / "reports" / "figs" / "T008_restored.jpg"
    fig.savefig(out, dpi=150, facecolor=SURF, pil_kwargs={"quality": 90})
    print(out, n)


if __name__ == "__main__":
    fig_ablation(load())
    fig_restored()
