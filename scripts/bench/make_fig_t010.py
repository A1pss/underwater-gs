"""T010：DTU-Water 上各方法随浊度档位的退化（两张折线图：Chamfer、PSNR），读 results/T010/summary.csv。

输出 reports/figs/T010_chamfer.png、reports/figs/T010_psnr.png。只画 5 个扫描凑齐（n = 5）的点，缺的档位不连线。
    python scripts/bench/make_fig_t010.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# 类别色按固定顺序分配（dataviz 参考调色板 1–6 号），方法与颜色一一对应，不随筛选变化
METHODS = [("uwpgsr_B4t", "UW-PGSR (ours, dir. B)", "#257de0"), ("pgsr", "PGSR", "#f47230"),
           ("2dgs", "2DGS", "#00b894"), ("ws", "WaterSplatting", "#f2a600"),
           ("a2", "uwgs-a2 (dir. A)", "#ee7fac"), ("3dgs", "3DGS", "#008a17")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def load():
    rows = list(csv.DictReader(open(ROOT / "results/T010/summary.csv")))
    data = {}
    for r in rows:
        if int(r["n"]) < 5:
            continue
        data.setdefault(r["method"], {})[int(r["level"][1:])] = r
    return data


def plot(data, key, ylabel, out, log=False):
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    ends = []
    for m, lab, col in METHODS:
        if m not in data:
            continue
        lv = sorted(data[m])
        ys = [float(data[m][l][key]) for l in lv]
        ax.plot(lv, ys, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=lab, zorder=3)
        ends.append([ys[-1], lv[-1], lab.split(" (")[0]])
    if log:
        ax.set_yscale("log")
    # 末端标签：按纵坐标排序后保证最小间距（对数轴在 log 空间里排），避免重叠
    f = (np.log10 if log else (lambda v: v))
    finv = ((lambda v: 10 ** v) if log else (lambda v: v))
    lo, hi = ax.get_ylim()
    gap = (f(hi) - f(lo)) * 0.055
    ends.sort(key=lambda e: e[0])
    pos = []
    for y, x, t in ends:
        q = f(y)
        if pos and q - pos[-1] < gap:
            q = pos[-1] + gap
        pos.append(q)
    for (y, x, t), q in zip(ends, pos):
        ax.annotate(t, (x, y), xytext=(x + 0.08, finv(q)), textcoords="data", va="center", fontsize=7.5, color=TEXT)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["L0", "L1", "L2", "L3"])
    ax.set_xlim(-0.2, 3.9)
    ax.set_xlabel("turbidity level (DTU-Water)", color=MUTED, fontsize=9)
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
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    print(f"-> {out}")


if __name__ == "__main__":
    d = load()
    plot(d, "chamfer", "Chamfer (mm, log scale, lower is better)", ROOT / "reports/figs/T010_chamfer.png", log=True)
    plot(d, "psnr", "PSNR (dB, test views)", ROOT / "reports/figs/T010_psnr.png")
