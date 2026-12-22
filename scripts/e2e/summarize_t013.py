#!/usr/bin/env python3
"""T013 汇总：results/T013/{runs,poses,dtu_level,dtu_scene,sotrue}.csv。

    python scripts/e2e/summarize_t013.py

- runs.csv     每次运行：数据集、场景、来源（colmap/da3）、模型（B0/B6）、种子、渲染、深度、Chamfer、位姿、训练时间、显存
- poses.csv    DTU-Water 每个场景两种来源的位姿求解：注册数、点数、ATE（相对）、RRE、耗时
- dtu_level.csv  浊度档 × 组合：5 个扫描的均值；另给“DA3 位姿准”（scan24/37/63）与“DA3 位姿差”（scan105/114）两组的均值；
                 并列真值位姿的参照（T010 pgsr、T011 B6 seed 0）
- sotrue.csv   场景 × 组合：3 种子均值 ± 标准差
"""
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1].parent
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs"))
RES = REPO / "results" / "T013"
SCANS = [24, 37, 63, 105, 114]
GOOD, BAD = [24, 37, 63], [105, 114]
COMBOS = ["colmap_B0", "colmap_B6", "da3_B0", "da3_B6", "da3ba_B6"]
KEYS = ["psnr", "ssim", "lpips_vgg", "depth_absrel", "chamfer", "pose_reg_rate", "pose_ate_rel", "pose_rre_deg",
        "num_test_views"]


def load_run(d: Path) -> dict | None:
    mj = d / "metrics.json"
    if not mj.exists():
        return None
    m = json.loads(mj.read_text())
    r = {k: m["metrics"].get(k) for k in KEYS if k in m["metrics"]}
    r["num_test_views"] = m.get("eval_info", {}).get("render", {}).get("num_test_views")
    e = m.get("efficiency") or {}
    r["train_min"], r["peak_mem_gb"] = e.get("train_min"), e.get("peak_mem_gb")
    return r


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def fmt(x, nd=4):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else x)


def write(path, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k)) for k in cols})


def main():
    RES.mkdir(parents=True, exist_ok=True)
    runs, poses = [], []
    for s in SCANS:
        for L in range(4):
            sc = f"scan{s}_L{L}"
            for src in ("colmap", "da3", "da3ba"):
                mj = OUT / "T013" / "poses" / sc / src / "meta.json"
                if mj.exists():
                    m = json.loads(mj.read_text())
                    poses.append({"scan": s, "level": L, "source": src, "registered": m.get("registered"),
                                  "num_images": m.get("num_images"), "num_points": m.get("num_points"),
                                  "ate_rel": m.get("pose_ate_rel"), "rre_deg": m.get("pose_rre_deg"),
                                  "auc30": m.get("pose_auc30"), "pose_s": m.get("total_s"),
                                  "ba_applied": m.get("ba_applied"), "init_points": m.get("init_points")})
                for v in ("B0", "B6"):
                    if src == "da3ba" and v == "B0":
                        continue
                    r = load_run(OUT / "T013" / sc / f"{src}_{v}")
                    if r:
                        runs.append({"dataset": "dtu_water", "scene": sc, "scan": s, "level": L, "combo": f"{src}_{v}",
                                     "seed": 0, **r})
    for d in sorted(glob.glob(str(OUT / "T013" / "sotrue" / "*" / "*"))):
        d = Path(d)
        name = d.name
        seed = int(name.split("_seed")[1]) if "_seed" in name else 0
        r = load_run(d)
        if r:
            runs.append({"dataset": "sotrue", "scene": d.parent.name, "combo": name.split("_seed")[0], "seed": seed, **r})
    write(RES / "runs.csv", runs)
    write(RES / "poses.csv", poses)
    pose_s = {(p["scan"], p["level"], p["source"]): p["pose_s"] for p in poses}
    # 真值位姿参照
    ref = defaultdict(dict)
    with open(REPO / "results" / "T010" / "runs.csv") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("pgsr", "uwpgsr_B6") and r["seed"] == "0":
                ref[(int(r["scan"]), int(r["level"]))][r["method"]] = r
    dtu = [r for r in runs if r["dataset"] == "dtu_water"]
    lv_rows, sc_rows = [], []
    for L in range(4):
        row = {"level": L}
        for c in COMBOS:
            for grp, scans in (("all", SCANS), ("good", GOOD), ("bad", BAD)):
                rr = [r for r in dtu if r["level"] == L and r["combo"] == c and r["scan"] in scans]
                n = len(rr)
                suf = "" if grp == "all" else f"_{grp}"
                row[f"{c}_psnr{suf}"] = mean([r.get("psnr") for r in rr])
                row[f"{c}_chamfer{suf}"] = mean([r.get("chamfer") for r in rr])
                if grp == "all":
                    row[f"{c}_n"] = n
                    row[f"{c}_ate_rel"] = mean([r.get("pose_ate_rel") for r in rr])
                    row[f"{c}_total_min"] = mean([(r.get("train_min") or 0) + (pose_s.get((r["scan"], L, c.split("_")[0])) or 0) / 60
                                                  for r in rr])
        for m in ("pgsr", "uwpgsr_B6"):
            for grp, scans in (("all", SCANS), ("good", GOOD), ("bad", BAD)):
                suf = "" if grp == "all" else f"_{grp}"
                vals = [ref[(s, L)][m] for s in scans if m in ref[(s, L)]]
                row[f"gt_{m}_psnr{suf}"] = mean([float(v["psnr"]) for v in vals])
                row[f"gt_{m}_chamfer{suf}"] = mean([float(v["chamfer"]) for v in vals])
        lv_rows.append(row)
    write(RES / "dtu_level.csv", lv_rows)
    for s in SCANS:
        for L in range(4):
            row = {"scan": s, "level": L}
            for c in COMBOS:
                rr = [r for r in dtu if r["scan"] == s and r["level"] == L and r["combo"] == c]
                if rr:
                    row[f"{c}_psnr"], row[f"{c}_chamfer"] = rr[0].get("psnr"), rr[0].get("chamfer")
            for m in ("pgsr", "uwpgsr_B6"):
                if m in ref[(s, L)]:
                    row[f"gt_{m}_chamfer"] = float(ref[(s, L)][m]["chamfer"])
            sc_rows.append(row)
    write(RES / "dtu_scene.csv", sc_rows)
    so = [r for r in runs if r["dataset"] == "sotrue"]
    so_rows = []
    for sc in sorted({r["scene"] for r in so}):
        for c in COMBOS:
            rr = [r for r in so if r["scene"] == sc and r["combo"] == c]
            if not rr:
                continue
            row = {"scene": sc, "combo": c, "n_seeds": len(rr)}
            for k in ("psnr", "ssim", "lpips_vgg", "train_min"):
                v = [r[k] for r in rr if r.get(k) is not None]
                row[k], row[f"{k}_std"] = float(np.mean(v)), float(np.std(v))
            row["num_test_views"] = rr[0].get("num_test_views")
            so_rows.append(row)
    write(RES / "sotrue.csv", so_rows)
    print(f"runs {len(runs)}（DTU {len(dtu)}，SOTRUE {len(so)}）")


if __name__ == "__main__":
    main()
