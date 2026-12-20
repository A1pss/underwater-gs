#!/usr/bin/env python3
"""T004：汇总三个前馈模型的位姿与深度指标，写 results/T004/*.csv，并在各方法目录写 metrics.json。

    python scripts/feedforward/eval_t004.py

参考：
- SeaThru-NeRF、Water3D、FLSea：数据集自带 / 整理时得到的 COLMAP sparse/0（非独立真值）；
- SOTRUE：poses_gt.txt（编码器真值，米）。另把 COLMAP SfM（sparse_sfm/0）作为一行对照。
深度：Water3D cv_*（COLMAP MVS 清洗深度）、FLSea（摄影测量深度，米），每场景一个全局中值尺度（docs/metrics.md 3.1），
SOTRUE 的 frames 列：stride2 隔帧 129 张（主结果）、all 全部 258 张、stride2_enh 对比度增强后（enhance.py）。
另给逐图中值对齐的 AbsRel/δ1 作补充（列名带 _pi）。
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval import depth_metrics as dm  # noqa: E402
from eval import pose_metrics as pm  # noqa: E402

DATA = Path(os.environ.get("UWGS_DATA", REPO / "data")) / "processed"
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs")) / "T004"
RES = REPO / "results" / "T004"
MODELS = ["vggt", "wat3r", "da3"]
POSE_KEYS = ["reg_rate", "num_frames", "ate_rmse", "ate_rel", "rre_deg", "rte_deg", "auc5", "auc15", "auc30"]
DEPTH_KEYS = ["depth_absrel", "depth_delta1", "depth_rmse", "depth_absrel_pi", "depth_delta1_pi", "num_images", "scale"]


def write_metrics_json(pred_dir: Path, dataset, scene, method, metrics, notes=""):
    f = pred_dir / "metrics.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {
        "task": "T004", "dataset": dataset, "scene": scene, "method": method, "seed": 0, "metrics": {}}
    d["metrics"].update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    meta = json.loads((pred_dir / "meta.json").read_text(encoding="utf-8"))
    d["efficiency"] = {"init_min": meta["init_min"], "peak_mem_gb": meta["peak_mem_gb"]}
    if notes:
        d["notes"] = notes
    f.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


def pose_eval(pred_dir: Path, ref: dict):
    pred = pm.read_poses_txt(pred_dir / "poses.txt")
    return pm.evaluate(pred, ref, names=list(pred))  # 在推理用到的帧上评估


def depth_eval(pred_dir: Path, scene_dir: Path):
    gts = dm.load_dir(scene_dir / "depth_gt")
    preds = dm.load_dir(pred_dir / "depth", names=list(gts))
    m, _ = dm.evaluate(preds, gts, align="median")
    mpi, _ = dm.evaluate(preds, gts, align="median_per_image")
    m["depth_absrel_pi"] = mpi["depth_absrel"]
    m["depth_delta1_pi"] = mpi["depth_delta1"]
    return m


def save_csv(name, rows, keys):
    RES.mkdir(parents=True, exist_ok=True)
    cols = [k for k in rows[0] if k not in keys] + keys
    with open(RES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", RES / name, len(rows))


def mean_rows(rows, group_key, keys, label_key):
    out = []
    for g in sorted({r[group_key] for r in rows}, key=lambda x: MODELS.index(x) if x in MODELS else 99):
        sub = [r for r in rows if r[group_key] == g]
        m = {label_key: "mean", group_key: g}
        for k in keys:
            vals = [r[k] for r in sub if isinstance(r.get(k), (int, float))]
            if vals:
                m[k] = float(np.mean(vals))
        out.append(m)
    return out


def main():
    # ---------------- SeaThru-NeRF 位姿
    rows = []
    for sc in sorted(p.name for p in (DATA / "seathru_nerf").iterdir()):
        ref = pm.read_colmap_poses(DATA / "seathru_nerf" / sc / "sparse" / "0")
        for m in MODELS:
            d = OUT / "seathru_nerf" / sc / m
            if not (d / "poses.txt").exists():
                continue
            r = pose_eval(d, ref)
            write_metrics_json(d, "seathru_nerf", sc, m, r, "参考位姿为数据集自带 COLMAP")
            rows.append({"scene": sc, "model": m, **r})
    if rows:
        save_csv("seathru_nerf_pose.csv", rows + mean_rows(rows, "model", POSE_KEYS, "scene"), POSE_KEYS)

    # ---------------- SOTRUE 位姿（真值）
    rows = []
    for lv in range(6):
        sc = f"turbid{lv}_trial1"
        sd = DATA / "sotrue" / sc
        ref = pm.read_poses_txt(sd / "poses_gt.txt")
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        # COLMAP 对照：在全部 258 帧上评估（未注册帧计入 reg_rate）
        sfm = sd / "sparse_sfm" / "0"
        if sfm.exists() and meta.get("colmap_registered", 0) > 0:
            r = pm.evaluate(pm.read_colmap_poses(sfm), ref)
        else:
            r = {"reg_rate": 0.0, "num_frames": len(ref)}
        rows.append({"level": lv, "ntu": meta["turbidity_ntu_measured_median"], "model": "colmap", "frames": "all", **r})
        for m in MODELS:
            for suf, fr in (("", "stride2"), ("_all", "all"), ("_enh", "stride2_enh")):
                d = OUT / "sotrue" / sc / (m + suf)
                if not (d / "poses.txt").exists():
                    continue
                r = pose_eval(d, ref)
                write_metrics_json(d, "sotrue", sc, m + suf, r, "参考为编码器真值位姿，ATE 单位米")
                rows.append({"level": lv, "ntu": meta["turbidity_ntu_measured_median"], "model": m, "frames": fr, **r})
    save_csv("sotrue_pose.csv", rows, POSE_KEYS)

    # ---------------- FLSea 深度 + 位姿（COLMAP 参考）
    rows_d, rows_p = [], []
    for sc in sorted(p.name for p in (DATA / "flsea_vi").iterdir()):
        sd = DATA / "flsea_vi" / sc
        ref = pm.read_colmap_poses(sd / "sparse" / "0")
        for m in MODELS:
            d = OUT / "flsea_vi" / sc / m
            if not (d / "poses.txt").exists():
                continue
            rp = pose_eval(d, ref)
            rd = depth_eval(d, sd)
            write_metrics_json(d, "flsea_vi", sc, m, {**rp, **rd},
                               "深度：摄影测量真值，全局中值尺度对齐；位姿参考为 COLMAP（非真值）")
            rows_p.append({"scene": sc, "model": m, **rp})
            rows_d.append({"scene": sc, "model": m, **rd})
    if rows_d:
        save_csv("flsea_depth.csv", rows_d + mean_rows(rows_d, "model", DEPTH_KEYS, "scene"), DEPTH_KEYS)
        save_csv("flsea_pose_vs_colmap.csv", rows_p + mean_rows(rows_p, "model", POSE_KEYS, "scene"), POSE_KEYS)

    # ---------------- Water3D 深度（cv_*）+ 位姿（全部 42 个，COLMAP 参考）
    rows_d, rows_p = [], []
    for sc in sorted(p.name for p in (DATA / "water3d").iterdir()):
        sd = DATA / "water3d" / sc
        ref = pm.read_colmap_poses(sd / "sparse" / "0")
        for m in MODELS:
            d = OUT / "water3d" / sc / m
            if not (d / "poses.txt").exists():
                continue
            rp = pose_eval(d, ref)
            res = dict(rp)
            rows_p.append({"scene": sc, "model": m, **rp})
            if sc.startswith("cv_"):
                rd = depth_eval(d, sd)
                res.update(rd)
                rows_d.append({"scene": sc, "model": m, **rd})
            write_metrics_json(d, "water3d", sc, m, res, "参考位姿与深度均为官方 COLMAP 结果，尺度任意")
    if rows_d:
        save_csv("water3d_depth.csv", rows_d + mean_rows(rows_d, "model", DEPTH_KEYS, "scene"), DEPTH_KEYS)
    if rows_p:
        save_csv("water3d_pose_vs_colmap.csv", rows_p + mean_rows(rows_p, "model", POSE_KEYS, "scene"), POSE_KEYS)


if __name__ == "__main__":
    main()
