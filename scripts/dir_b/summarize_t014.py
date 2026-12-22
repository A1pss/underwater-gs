#!/usr/bin/env python3
"""T014 汇总：介质参数误差、去水复原 PSNR、渲染 PSNR、Chamfer。输出 results/T014/{runs,summary}.csv。

    python scripts/dir_b/summarize_t014.py

- B6 取 T011 的结果（sRGB 介质；B∞ 与真值比较时把真值线性 B∞ 转成 sRGB，σ 直接比，仅作参考）；
- C1/C2/C3 取 $UWGS_OUT/T014/<scene>/<variant>；真值介质见各运行目录的 medium_gt.json（场景单位）；
- 复原 PSNR：测试视角 restored/（J / A）对无水原图，物体掩膜内，口径同 scripts/bench/restore_t010.py；
  另给“不复原”参照（带水图对无水原图）。
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "bench"))
from restore_t010 import load, psnr  # noqa: E402

DATA = Path(os.environ.get("UWGS_DATA", ROOT / "data")) / "processed"
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs"))
SCANS, LEVELS = [24, 37, 63], [1, 2, 3]
VARS = [("B6", "T011"), ("C1", "T014"), ("C2", "T014"), ("C3", "T014")]


def lin_to_srgb(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 0.0031308, None) ** (1 / 2.4) - 0.055)


def restore_psnr(scene: str, sc: int, d: Path | None) -> float:
    test = json.loads((DATA / "dtu_water" / scene / "split.json").read_text())["test"]
    vals = []
    for n in test:
        if d is None:
            pred, _ = load(DATA / "dtu_water" / scene / "images" / n)
        else:
            pred, _ = load(d / n)
        size = (pred.shape[1], pred.shape[0])
        clear, raw = load(DATA / "dtu" / f"scan{sc}" / "images" / n, size)
        alpha = np.asarray(raw.split()[-1].resize(size, Image.NEAREST)) > 127
        vals.append(psnr(pred, clear, alpha))
    return float(np.mean(vals))


def gt_medium(scene: str) -> dict:
    S = DATA / "dtu_water" / scene
    m = json.loads((S / "meta.json").read_text())
    s = float(np.load(S / "cameras.npz")["scale_mat_0"][0, 0]) / 1000.0
    return {"sigma_a": np.array(m["beta_D"]) * s, "sigma_b": np.array(m["beta_B"]) * s,
            "B_inf": np.array(m["B_inf_linear"])}


def main():
    rows = []
    for sc in SCANS:
        for lv in LEVELS:
            scene = f"scan{sc}_L{lv}"
            g = gt_medium(scene)
            rows.append({"scan": sc, "level": lv, "variant": "none", "restore_psnr": restore_psnr(scene, sc, None)})
            for v, task in VARS:
                d = OUT / task / scene / v
                mj = d / "metrics.json"
                if not mj.exists() or not (d / "test" / "restored").is_dir():
                    continue
                m = json.loads(mj.read_text())["metrics"]
                r = {"scan": sc, "level": lv, "variant": v, "psnr": m.get("psnr"), "chamfer": m.get("chamfer"),
                     "restore_psnr": restore_psnr(scene, sc, d / "test" / "restored")}
                med = json.loads((d / "test" / "medium.json").read_text())
                lin = med.get("linear", False)
                binf_gt = g["B_inf"] if lin else lin_to_srgb(g["B_inf"])
                for k, gt in (("sigma_a", g["sigma_a"]), ("sigma_b", g["sigma_b"]), ("B_inf", binf_gt)):
                    est = np.array(med[k])
                    r[f"{k}_relerr"] = float(np.mean(np.abs(est - gt) / np.abs(gt)))
                    for c, ch in enumerate("rgb"):
                        r[f"{k}_{ch}"] = float(est[c])
                        r[f"{k}_{ch}_gt"] = float(gt[c])
                rows.append(r)
    res = ROOT / "results" / "T014"
    res.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(res / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in cols})
    grp = defaultdict(list)
    for r in rows:
        grp[(r["level"], r["variant"])].append(r)
    keys = ["psnr", "chamfer", "restore_psnr", "sigma_a_relerr", "sigma_b_relerr", "B_inf_relerr"]
    summ = []
    for (lv, v), rr in sorted(grp.items(), key=lambda x: (x[0][0], ["none", "B6", "C1", "C2", "C3"].index(x[0][1]))):
        row = {"level": lv, "variant": v, "n": len(rr)}
        for k in keys:
            vals = [r[k] for r in rr if r.get(k) is not None]
            row[k] = f"{np.mean(vals):.4f}" if vals else ""
        summ.append(row)
    with open(res / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    for row in summ:
        print(row)


if __name__ == "__main__":
    main()
