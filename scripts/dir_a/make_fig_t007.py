#!/usr/bin/env python3
"""T007 作图：位姿对齐后测试 PSNR（三种子均值，误差线为标准差）。

左：SeaThru-NeRF 四个场景；右：SOTRUE turbid0、turbid1（含拆因素对照）。绿色为“参考位姿 + DA3 点云”对照（SeaThru 用 COLMAP 位姿，SOTRUE 用真值位姿）。
输出 reports/figs/T007_psnr.png

    python scripts/dir_a/make_fig_t007.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
_f = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _f.exists():
    font_manager.fontManager.addfont(str(_f))
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
TEXT, GRID, SURF = "#333333", "#e5e5e5", "#ffffff"

# 颜色跟方法走，两幅子图一致（默认分类色板按顺序取）
METHODS = [
    ("ws_colmap", "COLMAP 位姿 + 稀疏点", "#257de0"),
    ("ws_da3", "DA3 位姿 + DA3 点云", "#f47230"),
    ("uwgsa_da3", "DA3 + 位姿联合优化", "#00b894"),
    ("uwgsa_wat3r", "Wat3R + 位姿联合优化", "#f2a600"),
    ("ws_gt", "真值位姿 + 真值三角化点", "#ee7fac"),
    ("ws_gtd", "参考位姿（真值 / COLMAP）+ DA3 点云", "#008a17"),
    ("ws_colmapd", "参考位姿（真值 / COLMAP）+ DA3 点云", "#008a17"),
    ("ws_da3sub", "DA3 位姿 + DA3 点云下采样", "#6a4ce2"),
]


def load(name):
    return {(r["scene"], r["method"]): r for r in csv.DictReader(open(REPO / "results" / "T007" / f"{name}.csv", encoding="utf-8"))}


def panel(ax, data, scenes, labels, methods, title):
    ms = [m for m in METHODS if m[0] in methods]
    w = 0.8 / len(ms)
    for j, (m, lab, c) in enumerate(ms):
        xs, ys, es = [], [], []
        for i, sc in enumerate(scenes):
            r = data.get((sc, m))
            if r and r["ttpo_psnr"]:
                xs.append(i - 0.4 + w * (j + 0.5))
                ys.append(float(r["ttpo_psnr"]))
                es.append(float(r["ttpo_psnr_std"] or 0))
        ax.bar(xs, ys, w * 0.92, color=c, label=lab, edgecolor=SURF, linewidth=1,
               yerr=es, error_kw=dict(ecolor=TEXT, lw=0.8, capsize=2))
    ax.set_xticks(range(len(scenes)), labels, color=TEXT)
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT)


def main():
    st, so = load("seathru_nerf"), load("sotrue")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[4, 2.6]))
    panel(axes[0], st, ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"],
          ["Curasao", "IUI3", "JapaneseGardens", "Panama"],
          {"ws_colmap", "ws_colmapd", "ws_da3", "uwgsa_da3", "uwgsa_wat3r"}, "SeaThru-NeRF")
    axes[0].set_ylim(18, 34)
    axes[0].set_ylabel("位姿对齐后测试 PSNR（dB）", color=TEXT)
    panel(axes[1], so, ["turbid0_trial1", "turbid1_trial1"], ["清水（0 档）", "2 NTU（1 档）"],
          {"ws_colmap", "ws_da3", "uwgsa_da3", "ws_gt", "ws_gtd", "ws_da3sub"}, "SOTRUE")
    axes[1].set_ylim(26, 36)
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = REPO / "reports" / "figs" / "T007_psnr.png"
    fig.savefig(out, dpi=200, facecolor=SURF)
    print(out)


if __name__ == "__main__":
    main()
