"""T013：完整流程在 DTU-Water 上随浊度的 Chamfer 与 PSNR（5 个扫描均值），读 results/T013/dtu_level.csv。

线型说明见文字标签：实线是从图像出发的完整流程（位姿来源 + 表面模型），虚线是真值位姿的参照（T010/T011）。
输出 reports/figs/T013_chamfer.png、reports/figs/T013_psnr.png。
    python scripts/e2e/make_fig_t013.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# 类别色按固定顺序（dataviz 参考调色板），表面模型同色：UW-PGSR 蓝、PGSR 橙；位姿来源用线型与标记区分
LINES = [
    ("gt_uwpgsr_B6", "GT pose + UW-PGSR", "#257de0", "--", "o"),
    ("gt_pgsr", "GT pose + PGSR", "#f47230", "--", "o"),
    ("colmap_B6", "COLMAP + UW-PGSR", "#257de0", "-", "s"),
    ("colmap_B0", "COLMAP + PGSR", "#f47230", "-", "s"),
    ("da3ba_B6", "DA3+BA + UW-PGSR", "#00b894", "-", "D"),
    ("da3_B6", "DA3 + UW-PGSR", "#ee7fac", "-", "^"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def plot(rows, key, ylabel, out, log=False):
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    ends = []
    for m, lab, col, ls, mk in LINES:
        lv, ys = [], []
        for r in rows:
            v = r.get(f"{m}_{key}", "")
            if v:
                lv.append(int(r["level"]))
                ys.append(float(v))
        if not ys:
            continue
        ax.plot(lv, ys, color=col, ls=ls, lw=2, marker=mk, ms=5, mec="white", mew=1.2, label=lab, zorder=3)
        ends.append([ys[-1], lv[-1], lab])
    if log:
        ax.set_yscale("log")
    f = np.log10 if log else (lambda v: v)
    finv = (lambda v: 10 ** v) if log else (lambda v: v)
    lo, hi = ax.get_ylim()
    gap = (f(hi) - f(lo)) * 0.06
    ends.sort(key=lambda e: e[0])
    pos = []
    for y, x, t in ends:
        q = f(y)
        if pos and q - pos[-1] < gap:
            q = pos[-1] + gap
        pos.append(q)
    for (y, x, t), q in zip(ends, pos):
        ax.annotate(t, (x, y), xytext=(x + 0.08, finv(q)), textcoords="data", va="center", fontsize=7, color=TEXT)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["L0", "L1", "L2", "L3"])
    ax.set_xlim(-0.2, 4.4)
    ax.set_xlabel("turbidity level (DTU-Water), mean of 5 scans", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, which="both")
    if log:
        from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
        ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(out)
    print(f"-> {out}")


def main():
    rows = list(csv.DictReader(open(ROOT / "results/T013/dtu_level.csv")))
    figs = ROOT / "reports" / "figs"
    plot(rows, "chamfer", "Chamfer distance (mm, log scale)", figs / "T013_chamfer.png", log=True)
    plot(rows, "psnr", "test-view PSNR (dB)", figs / "T013_psnr.png")


if __name__ == "__main__":
    main()
