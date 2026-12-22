"""T012 汇总：真实水下数据上的 UW-PGSR 与 PGSR、方向 A 的对比，以及独占单卡的效率表。

读：
  $UWGS_OUT/T012/<dataset>/<scene>/<variant>[_seedN]/{metrics.json, depth_metrics.json}
  results/T008/ablation.csv（方向 A：A0 = uwgsa，A4 = 透射率加权先验，A6 = 完整；FLSea 深度与渲染，三种子均值）
  results/T007/sotrue.csv（WaterSplatting 真值位姿 ws_gt，三种子均值）
  效率：$UWGS_OUT/T010/scan24_L2/<method>_seed9、$UWGS_OUT/T011/scan24_L2/B6_seed9 的 efficiency.json（ws、a2 的 FPS 在 test/efficiency.json）
输出 results/T012/{render.csv, depth.csv, efficiency.csv}，并在终端打印。

    python scripts/dir_b/summarize_t012.py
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
RES = ROOT / "results" / "T012"


def rj(p):
    try:
        return json.loads(Path(p).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write(rows, name):
    RES.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {RES / name}（{len(rows)} 行）")


def main():
    g = defaultdict(list)
    for d in sorted((OUT / "T012").glob("*/*/*")):
        if d.parts[-3] in ("data", "logs") or not d.is_dir():
            continue
        ds, sc, name = d.parts[-3], d.parts[-2], d.name
        m = re.match(r"(.+)_seed(\d+)$", name)
        var = m.group(1) if m else name
        mj = rj(d / "metrics.json")
        if not mj:
            continue
        row = dict(mj["metrics"])
        dm = rj(d / "depth_metrics.json")
        if dm:
            row["depth_absrel"], row["depth_delta1"] = dm["depth_absrel"], dm["depth_delta1"]
        g[(ds, sc, var)].append(row)
    render, depth = [], []
    for (ds, sc, var), rs in sorted(g.items()):
        r = {"dataset": ds, "scene": sc, "method": f"uwpgsr_{var}", "n_seeds": len(rs)}
        for k in ["psnr", "ssim", "lpips_vgg"]:
            v = np.array([x[k] for x in rs])
            r[k], r[k + "_std"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
        render.append(r)
        if "depth_absrel" in rs[0]:
            v = np.array([x["depth_absrel"] for x in rs])
            depth.append({"scene": sc, "method": f"uwpgsr_{var}", "n_seeds": len(rs), "depth_absrel": float(v.mean()),
                          "depth_absrel_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                          "depth_delta1": float(np.mean([x["depth_delta1"] for x in rs]))})
    # 方向 A（T008）与 WaterSplatting（T007）
    for r in csv.DictReader(open(ROOT / "results/T008/ablation.csv")):
        if r["dataset"] == "flsea_vi" and r["group"] in ("A0", "A4", "A6"):
            render.append({"dataset": "flsea_vi", "scene": r["scene"], "method": f"T008_{r['group']}", "n_seeds": int(r["n_seeds"]),
                           "psnr": float(r["direct_psnr"]), "psnr_ttpo": float(r["ttpo_psnr"]),
                           "ssim": float(r["ttpo_ssim"]), "lpips_vgg": float(r["ttpo_lpips_vgg"])})
            depth.append({"scene": r["scene"], "method": f"T008_{r['group']}", "n_seeds": int(r["n_seeds"]),
                          "depth_absrel": float(r["depth_absrel"]), "depth_absrel_std": float(r["depth_absrel_std"]),
                          "depth_delta1": float(r["depth_delta1"])})
    for r in csv.DictReader(open(ROOT / "results/T007/sotrue.csv")):
        if r["method"] in ("ws_gt", "uwgsa_gt") and r["scene"] in ("turbid0_trial1", "turbid1_trial1", "turbid2_trial1"):
            render.append({"dataset": "sotrue", "scene": r["scene"], "method": f"T007_{r['method']}", "n_seeds": int(r["n_seeds"]),
                           "psnr": float(r["direct_psnr"]), "psnr_ttpo": float(r["ttpo_psnr"]),
                           "ssim": float(r["direct_ssim"]), "lpips_vgg": float(r["direct_lpips_vgg"])})
    write(render, "render.csv")
    write(depth, "depth.csv")
    # 效率
    eff = []
    runs = [("3dgs", OUT / "T010/scan24_L2/3dgs_seed9"), ("2dgs", OUT / "T010/scan24_L2/2dgs_seed9"),
            ("pgsr", OUT / "T010/scan24_L2/pgsr_seed9"), ("ws", OUT / "T010/scan24_L2/ws_seed9"),
            ("a2", OUT / "T010/scan24_L2/a2_seed9"), ("uwpgsr_B6", OUT / "T011/scan24_L2/B6_seed9")]
    for m, d in runs:
        e = rj(d / "efficiency.json") or {}
        et = rj(d / "test/efficiency.json") or {}
        mj = (rj(d / "metrics.json") or {}).get("metrics", {})
        eff.append({"method": m, "train_min": e.get("train_min"), "peak_mem_gb": e.get("peak_mem_gb"),
                    "fps": e.get("fps", et.get("fps")), "num_gaussians": e.get("num_gaussians", et.get("num_gaussians")),
                    "psnr": mj.get("psnr"), "chamfer": mj.get("chamfer")})
    write(eff, "efficiency.csv")


if __name__ == "__main__":
    main()
