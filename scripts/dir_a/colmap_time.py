#!/usr/bin/env python3
"""T007：COLMAP（pycolmap 4.2.1，CPU SIFT）从头重建的耗时，与前馈推理时间（T004 meta.json 的 infer_s）对比。

流程与 T002 一致：SIFT 特征（单相机，内参由 COLMAP 估计）→ 匹配（SeaThru-NeRF 全量匹配；SOTRUE 顺序匹配，同 T002）
→ 增量式建图。只计时与记录注册率，不替换任何数据。线程数固定为 --threads。
SOTRUE 用 T004/T007 同一份隔帧 129 张。输出 results/T007/colmap_time.csv。

    python scripts/dir_a/colmap_time.py [--threads 16]
"""
import argparse
import csv
import os
import shutil
import tempfile
import time
from pathlib import Path

import pycolmap

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", REPO / "data")) / "processed"
SCR = Path(os.environ.get("UWGS_OUT", REPO / "outputs")) / "T007" / "colmap_time"


def run(name, images, matcher, threads):
    work = SCR / name
    shutil.rmtree(work, ignore_errors=True)
    (work / "images").mkdir(parents=True)
    for p in images:
        (work / "images" / p.name).symlink_to(p)
    db = work / "database.db"
    t0 = time.time()
    eo = pycolmap.FeatureExtractionOptions() if hasattr(pycolmap, "FeatureExtractionOptions") else None
    kw = {}
    if eo is not None:
        eo.num_threads = threads
        kw["extraction_options"] = eo
    pycolmap.extract_features(db, work / "images", camera_mode=pycolmap.CameraMode.SINGLE, **kw)
    t1 = time.time()
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(db)
    else:
        pycolmap.match_sequential(db)
    t2 = time.time()
    mo = pycolmap.IncrementalPipelineOptions()
    mo.num_threads = threads
    maps = pycolmap.incremental_mapping(db, work / "images", work / "sfm", options=mo)
    t3 = time.time()
    reg = max((r.num_reg_images() for r in maps.values()), default=0)
    return {"scene": name, "frames": len(images), "matcher": matcher, "threads": threads,
            "extract_s": round(t1 - t0, 1), "match_s": round(t2 - t1, 1), "mapping_s": round(t3 - t2, 1),
            "total_min": round((t3 - t0) / 60, 3), "registered": reg, "reg_rate": round(reg / len(images), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    jobs = []
    for sc in ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]:
        jobs.append((f"seathru_nerf/{sc}", sorted((DATA / "seathru_nerf" / sc / "images").iterdir()), "exhaustive"))
    for lv in range(3):
        sc = f"turbid{lv}_trial1"
        jobs.append((f"sotrue/{sc}", sorted((DATA / "sotrue" / sc / "images").iterdir())[::2], "sequential"))
    rows = []
    for name, imgs, m in jobs:
        r = run(name, imgs, m, a.threads)
        print(r, flush=True)
        rows.append(r)
    out = REPO / "results" / "T007"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "colmap_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
