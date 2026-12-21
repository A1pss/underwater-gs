"""T010 汇总：DTU-Water 上各方法 × 档位的渲染、深度、几何指标。

读 $UWGS_OUT/T010/<scan>_L<k>/<method>[_seedN]/metrics.json（跳过以 _ 开头的目录，那是作废的运行），
另外把 T011 的 UW-PGSR 变体（$UWGS_OUT/T011/<scan>_L<k>/<变体>）作为方法 uwpgsr_<变体> 一并列出。
输出：
  results/T010/runs.csv     逐运行
  results/T010/summary.csv  方法 × 档位，主表 5 个扫描（24、37、63、105、114）seed 0 的均值；n 为实际凑齐的扫描数
  results/T010/seeds.csv    scan24_L2 三种子的均值 ± 标准差
    python scripts/bench/summarize_t010.py
"""
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))
RES = ROOT / "results" / "T010"
SCANS = [24, 37, 63, 105, 114]
UW = ["B0", "B0p", "B1", "B1d", "B2", "B4", "B4t", "B5", "B5s", "B6", "B7"]
METHODS = ["3dgs", "2dgs", "pgsr", "ws", "a2"] + [f"uwpgsr_{v}" for v in UW]
KEYS = ["psnr", "ssim", "lpips_vgg", "depth_absrel", "depth_delta1", "chamfer", "chamfer_acc", "chamfer_comp"]
EFF = ["train_min", "peak_mem_gb"]


def collect():
    rows = []
    for task in ["T010", "T011"]:
        for d in sorted((OUT / task).glob("scan*_L*")):
            m = re.match(r"scan(\d+)_L(\d)$", d.name)
            if not m:
                continue
            for r in sorted(d.iterdir()):
                if not r.is_dir() or r.name.startswith("_"):
                    continue
                name = r.name
                seed = 0
                ms = re.match(r"(.+)_seed(\d+)$", name)
                if ms:
                    name, seed = ms.group(1), int(ms.group(2))
                if task == "T011":
                    name = f"uwpgsr_{name}"
                if name not in METHODS:
                    continue
                mj = r / "metrics.json"
                if not mj.exists():
                    continue
                j = json.loads(mj.read_text())
                met, eff = j.get("metrics", {}), j.get("efficiency", {})
                if "chamfer" not in met:
                    continue
                row = {"scan": int(m.group(1)), "level": int(m.group(2)), "method": name, "seed": seed}
                row.update({k: met.get(k) for k in KEYS})
                row.update({k: eff.get(k) for k in EFF})
                rows.append(row)
    return rows


def write(rows, path, keys=None):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = keys or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {path}（{len(rows)} 行）")


def main():
    rows = collect()
    write(sorted(rows, key=lambda r: (r["level"], r["scan"], METHODS.index(r["method"]), r["seed"])), RES / "runs.csv")
    g = defaultdict(list)
    for r in rows:
        if r["seed"] == 0 and r["scan"] in SCANS:
            g[(r["method"], r["level"])].append(r)
    summ = []
    for (meth, lv), rs in sorted(g.items(), key=lambda x: (x[0][1], METHODS.index(x[0][0]))):
        s = {"level": f"L{lv}", "method": meth, "n": len(rs), "scans": " ".join(str(r["scan"]) for r in sorted(rs, key=lambda r: r["scan"]))}
        for k in KEYS + EFF:
            v = [r[k] for r in rs if r[k] is not None]
            s[k] = float(np.mean(v)) if v else None
        summ.append(s)
    write(summ, RES / "summary.csv")
    sd = defaultdict(list)
    for r in rows:
        if r["scan"] == 24 and r["level"] == 2:
            sd[r["method"]].append(r)
    seeds = []
    for meth in METHODS:
        rs = sd.get(meth, [])
        if not rs:
            continue
        s = {"method": meth, "n_seeds": len(rs)}
        for k in ["psnr", "depth_absrel", "chamfer"]:
            v = np.array([r[k] for r in rs])
            s[k + "_mean"] = float(v.mean())
            s[k + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        seeds.append(s)
    write(seeds, RES / "seeds.csv")


if __name__ == "__main__":
    main()
