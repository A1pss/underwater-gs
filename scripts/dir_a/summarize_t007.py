#!/usr/bin/env python3
"""T007 汇总：三种子均值 ± 样本标准差（ddof=1）。

    python scripts/dir_a/summarize_t007.py

读 $UWGS_OUT/T007/<dataset>/<scene>/<run>[_seedN]/{direct,ttpo}/metrics.json 与 poses_train_{init,opt}.txt，写：
- results/T007/runs.csv：每次运行一行（渲染两种评测 + 训练视角位姿优化前后）
- results/T007/seathru_nerf.csv、results/T007/sotrue.csv：按 场景 × 方法 汇总
- results/T007/pose_after_opt.csv：训练视角位姿优化前 / 后与参考比较（SOTRUE 参考为真值，SeaThru-NeRF 为 COLMAP）
"""
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval import pose_metrics as pm  # noqa: E402

OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs")) / "T007"
DATA = Path(os.environ.get("UWGS_DATA", REPO / "data")) / "processed"
RES = REPO / "results" / "T007"
RKEYS = ["psnr", "ssim", "lpips_vgg", "lpips_alex"]
PKEYS = ["ate_rel", "rre_deg", "rte_deg", "auc5", "auc30"]


def ref_poses(ds, sc):
    if ds == "sotrue":
        return pm.read_poses_txt(DATA / ds / sc / "poses_gt.txt")
    return pm.read_colmap_poses(DATA / ds / sc / "sparse" / "0")


def main():
    rows = []
    for ds in ("seathru_nerf", "sotrue"):
        for scd in sorted((OUT / ds).glob("*")):
            if not scd.is_dir():
                continue
            ref = ref_poses(ds, scd.name)
            for rd in sorted(scd.iterdir()):
                if not (rd / "ttpo" / "metrics.json").exists() or rd.name.startswith("a2"):
                    continue  # a2*：T008 的运行，由 summarize_t008.py 汇总
                m = re.match(r"(.+?)(?:_seed(\d+))?$", rd.name)
                method, seed = m.group(1), int(m.group(2) or 0)
                r = {"dataset": ds, "scene": scd.name, "method": method, "seed": seed}
                for sub in ("direct", "ttpo"):
                    mm = json.loads((rd / sub / "metrics.json").read_text())
                    for k in RKEYS:
                        r[f"{sub}_{k}"] = mm["metrics"].get(k)
                    r["num_test"] = mm.get("eval_info", {}).get("render", {}).get("num_test_views")
                eff = json.loads((rd / "efficiency.json").read_text()) if (rd / "efficiency.json").exists() else {}
                r["train_min"] = eff.get("train_min")
                r["peak_mem_gb"] = eff.get("peak_mem_gb")
                r["fps"] = eff.get("fps")
                r["num_gaussians"] = eff.get("num_gaussians")
                for f in ("init", "opt"):
                    p = rd / f"poses_train_{f}.txt"
                    if p.exists():
                        pr = pm.read_poses_txt(p)
                        e = pm.evaluate(pr, ref, names=list(pr))
                        for k in PKEYS:
                            r[f"pose_{f}_{k}"] = e.get(k)
                delta = rd / "ttpo" / "test_pose_delta.json"
                if delta.exists():
                    v = json.loads(delta.read_text())["views"].values()
                    r["ttpo_rot_deg"] = float(np.mean([x["rot_deg"] for x in v]))
                rows.append(r)
    RES.mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
    with open(RES / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["scene"], r["method"])].append(r)
    keys = [f"{s}_{k}" for s in ("ttpo", "direct") for k in RKEYS] + \
           [f"pose_{f}_{k}" for f in ("init", "opt") for k in PKEYS] + ["ttpo_rot_deg", "train_min", "peak_mem_gb", "fps", "num_gaussians"]
    for ds in ("seathru_nerf", "sotrue"):
        out = []
        for (d, sc, me), rs in sorted(groups.items()):
            if d != ds:
                continue
            o = {"scene": sc, "method": me, "n_seeds": len(rs)}
            for k in keys:
                v = [x[k] for x in rs if x.get(k) is not None]
                if v:
                    o[k] = round(float(np.mean(v)), 4)
                    o[k + "_std"] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else ""
            out.append(o)
        if out:
            cols = list(dict.fromkeys(k for o in out for k in o))
            with open(RES / f"{ds}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(out)
            print("wrote", RES / f"{ds}.csv", len(out))
    pr = [r for r in rows if "pose_opt_rre_deg" in r]
    with open(RES / "pose_after_opt.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["dataset", "scene", "method", "seed"] + [f"pose_{x}_{k}" for x in ("init", "opt") for k in PKEYS]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(pr)


if __name__ == "__main__":
    main()
