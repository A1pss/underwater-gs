#!/usr/bin/env python3
"""T013：DTU-Water 一个场景的两种“位姿 + 初始化”来源，并建 PGSR 数据视图。

    source scripts/feedforward/env.sh
    CUDA_VISIBLE_DEVICES=<gpu> python scripts/e2e/poses_t013.py --scene scan24_L2 --source colmap|da3 [--threads 16]

两种来源都用该场景全部 49 张图（和实际使用时一样，测试图也参与求位姿；训练只用 train 图）：
  colmap：pycolmap 4.2.1（CPU SIFT，单相机 PINHOLE，内参由 COLMAP 估计）→ 全量匹配 → 增量式建图，取注册图像最多的模型；
  da3   ：scripts/feedforward/infer.py --model da3（位姿、内参、点云、深度、置信度一次前馈得到）。
输出：
  $UWGS_OUT/T013/poses/<scene>/<source>/  原始结果，meta.json 记耗时、注册数、峰值显存（da3）
  $UWGS_OUT/T013/data/<scene>/<source>/   PGSR 数据视图：images、images_2（链接 T010 视图）、sparse/{cameras,images,points3D}.*、
                                          split.json（文件名去扩展名，固定 DTU-Water 原划分）、prior/{depth,conf}（DA3 深度先验）
先验：da3 来源直接用同一次推理的深度（与位姿同一坐标系）；colmap 来源把同一份 DA3 深度按两套相机中心的 Sim(3) 尺度换到 COLMAP 单位
（COLMAP 注册不到的图没有先验）。先验在两种来源下来自同一次 DA3 推理，区别只在位姿与初始点云。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.pose_metrics import camera_centers, evaluate, load_poses, umeyama  # noqa: E402

DATA = Path(os.environ.get("UWGS_DATA", REPO / "data"))
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs"))


def run_colmap(S: Path, work: Path, threads: int) -> dict:
    import pycolmap
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    db = work / "database.db"
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    eo = pycolmap.FeatureExtractionOptions()
    eo.num_threads = threads
    t0 = time.time()
    pycolmap.extract_features(db, S / "images", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo, device=pycolmap.Device.cpu)
    t1 = time.time()
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    t2 = time.time()
    mo = pycolmap.IncrementalPipelineOptions()
    mo.num_threads = threads
    maps = pycolmap.incremental_mapping(db, S / "images", work / "sfm", options=mo)
    t3 = time.time()
    meta = {"extract_s": t1 - t0, "match_s": t2 - t1, "mapping_s": t3 - t2, "total_s": t3 - t0, "threads": threads,
            "num_models": len(maps), "registered": 0, "num_points": 0}
    if maps:
        best = max(maps.values(), key=lambda r: r.num_reg_images())
        out = work / "sparse"
        out.mkdir()
        best.write_binary(str(out))
        meta.update(registered=best.num_reg_images(), num_points=best.num_points3D())
    return meta


def run_da3(S: Path, work: Path) -> dict:
    if not (work / "poses.txt").exists():
        subprocess.run([sys.executable, str(REPO / "scripts/feedforward/infer.py"), "--model", "da3",
                        "--scene", str(S), "--out", str(work)], check=True)
    m = json.loads((work / "meta.json").read_text())
    pts = sum(1 for l in open(work / "colmap/sparse/0/points3D.txt") if l.strip() and not l.startswith("#"))
    return {"total_s": m.get("infer_s"), "peak_mem_gb": m.get("peak_mem_gb", m.get("peak_mem")),
            "registered": len(load_poses(work / "poses.txt")), "num_points": pts, "da3_meta": m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--source", required=True, choices=["colmap", "da3"])
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    S = DATA / "processed" / "dtu_water" / a.scene
    work = OUT / "T013" / "poses" / a.scene / a.source
    if (work / "meta.json").exists():   # 已求过：只重建数据视图与先验
        meta = json.loads((work / "meta.json").read_text())
    else:
        meta = run_colmap(S, work, a.threads) if a.source == "colmap" else run_da3(S, work)
    sparse = work / ("sparse" if a.source == "colmap" else "colmap/sparse/0")
    gt = {Path(k).stem: v for k, v in load_poses(S / "sparse" / "0").items()}
    sp = json.loads((S / "split.json").read_text())
    stem = lambda n: Path(n).stem  # noqa: E731
    if meta["registered"] >= 3:
        pred = {Path(k).stem: v for k, v in load_poses(sparse).items()}
        ev = evaluate(pred, gt)
        meta.update({f"pose_{k}": v for k, v in ev.items()})
        meta["reg_train"] = sum(stem(n) in pred for n in sp["train"])
        meta["reg_test"] = sum(stem(n) in pred for n in sp["test"])
    meta["source"], meta["scene"], meta["num_images"] = a.source, a.scene, len(gt)
    (work / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps({k: v for k, v in meta.items() if k != "da3_meta"}, default=float))
    if meta["registered"] < 3:
        print("位姿求解失败，不建数据视图")
        return
    # PGSR 数据视图
    V = OUT / "T013" / "data" / a.scene / a.source
    (V / "sparse").mkdir(parents=True, exist_ok=True)
    for n, tgt in [("images", S / "images"), ("images_2", OUT / "T010" / "data" / a.scene / "images_2")]:
        if not (V / n).exists():
            (V / n).symlink_to(tgt)
    for f in sparse.iterdir():
        d = V / "sparse" / f.name
        if d.is_symlink() or d.exists():
            d.unlink()
        d.symlink_to(f)
    (V / "split.json").write_text(json.dumps({"train": [stem(n) for n in sp["train"]],
                                              "test": [stem(n) for n in sp["test"]]}, indent=1))
    # 渲染评测用的真值目录：只含有位姿的测试帧（COLMAP 可能漏注册）
    reg = {Path(k).stem for k in load_poses(sparse)}
    eg = V / "evalgt"
    eg.mkdir(exist_ok=True)
    if not (eg / "images").exists():
        (eg / "images").symlink_to(S / "images")
    (eg / "split.json").write_text(json.dumps({"train": [n for n in sp["train"] if stem(n) in reg],
                                               "test": [n for n in sp["test"] if stem(n) in reg]}, indent=1))
    # 先验：同一次 DA3 推理（需先跑 --source da3）
    ff = OUT / "T013" / "poses" / a.scene / "da3"
    if not (ff / "poses.txt").exists():
        print("缺 DA3 推理结果，先验未写")
        return
    s = 1.0
    if a.source == "colmap":
        pd = {Path(k).stem: v for k, v in load_poses(ff / "poses.txt").items()}
        pc = {Path(k).stem: v for k, v in load_poses(sparse).items()}
        names = sorted(set(pd) & set(pc))
        s, _, _ = umeyama(camera_centers(np.stack([pd[n] for n in names])),
                          camera_centers(np.stack([pc[n] for n in names])), with_scale=True)
        keep = set(pc)
    else:
        keep = None
    for k in ("depth", "conf"):
        (V / "prior" / k).mkdir(parents=True, exist_ok=True)
    for p in sorted((ff / "depth").glob("*.npy")):
        if keep is not None and p.stem not in keep:
            continue
        np.save(V / "prior" / "depth" / p.name, (np.load(p) * s).astype(np.float32))
        c = ff / "conf" / p.name
        if c.exists():
            shutil.copyfile(c, V / "prior" / "conf" / p.name)
    (V / "prior" / "meta.json").write_text(json.dumps({"scale_da3_to_view": float(s)}))


if __name__ == "__main__":
    main()
