"""T003：把 seed 0/1/2 的 metrics.json 汇总成均值 ± 标准差（样本标准差，ddof=1），写 results/T003/seathru_nerf_3seeds.csv。

方法目录约定：<method>（seed 0）、<method>_seed1、<method>_seed2。
    python scripts/baselines/seed_summary.py
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))
SCENES = ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]
METHODS = ["3dgs", "water_splatting", "seasplat"]
KEYS = [("metrics", k) for k in ["psnr", "ssim", "lpips_vgg", "lpips_alex"]] + \
       [("efficiency", k) for k in ["train_min", "fps", "peak_mem_gb", "num_gaussians"]]


def main():
    rows = []
    for s in SCENES:
        for m in METHODS:
            runs = []
            for d in [m, f"{m}_seed1", f"{m}_seed2"]:
                f = OUT / "T003/seathru_nerf" / s / d / "metrics.json"
                if f.exists():
                    runs.append(json.loads(f.read_text()))
            row = {"scene": s, "method": m, "n_seeds": len(runs)}
            for sec, k in KEYS:
                v = np.array([r[sec][k] for r in runs if k in r.get(sec, {})], dtype=float)
                row[f"{k}_mean"] = round(float(v.mean()), 4) if len(v) else ""
                row[f"{k}_std"] = round(float(v.std(ddof=1)), 4) if len(v) > 1 else ""
            rows.append(row)
            print(s, m, len(runs), row["psnr_mean"], row["psnr_std"])
    p = ROOT / "results/T003/seathru_nerf_3seeds.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", p)


if __name__ == "__main__":
    main()
