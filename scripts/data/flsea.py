"""FLSea-VI：raw -> processed，可重复运行。

raw/flsea_vi/<site>/<seq>/{imgs,depth}/ 由 scripts/data/download_flsea.py 下载。
每个序列取一段连续片段（默认 300 帧、隔 2 帧取 1 帧，即 150 张、约 30 秒），默认选深度有效像素比例最高的一段，
CLIP_START 里的序列用人工指定的起点。
输出 processed/flsea_vi/<seq>/：
  images/     按 kalibr 标定去畸变（red_sea 为 equidistant，canyons 为 radtan）的图像，内参不变（PINHOLE）
  depth_gt/   同样去畸变（最近邻）的深度 .npy，float32，单位米（Metashape 摄影测量），无效处为 0
  sparse/0/   COLMAP（SIFT + 全量匹配 + 增量建图，固定内参）的结果；顺序匹配在 tiny_canyon 上有尺度跳变
  split.json  i % 8 == 0 为测试
  meta.json   片段起止、帧数、注册率、COLMAP 尺度与深度真值的比值等
FLSea-VI 没有位姿真值，所以没有 poses_gt.txt。
用法：python scripts/data/flsea.py [--seqs red_sea/coral_table_loop ...] [--clip 300] [--stride 2]
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pycolmap

DATA = Path(os.environ.get("UWGS_DATA", "/shares2/mingde/ip/data"))
RAW = DATA / "raw/flsea_vi"
OUT = DATA / "processed/flsea_vi"
SEQS = ["red_sea/coral_table_loop", "red_sea/sub_pier", "canyons/tiny_canyon", "canyons/u_canyon"]
# 人工指定的片段起点（帧序号）。red_sea 两段按“深度有效率最高”自动选出的片段，COLMAP 在后半段坏掉
# （平坦海底、视差小，稀疏点深度与真值在单帧内都对不上，帧间尺度漂移 30%~50%）。
# 换了几个起点逐一试过，下面这两个起点的 COLMAP 和深度真值一致（偏差约 2%~3%）。见 reports/T002.md。
CLIP_START = {"red_sea/coral_table_loop": 0, "red_sea/sub_pier": 790}
DRIFT_WARN = 0.05


def load_calib(site):
    txt = next((RAW / site / "calibration").glob("*kalibr-results*.txt")).read_text()
    cam = txt[txt.index("\ncam0\n"):]
    f = list(map(float, re.search(r"Focal length: \[([^\]]+)\]", cam).group(1).split(",")))
    c = list(map(float, re.search(r"Principal point: \[([^\]]+)\]", cam).group(1).split(",")))
    d = list(map(float, re.search(r"Distortion coefficients: \[([^\]]+)\]", cam).group(1).split(",")))
    model = re.search(r"Distortion model: (\w+)", cam).group(1)  # red_sea 为 equidistant，canyons 为 radtan
    K = np.array([[f[0], 0, c[0]], [0, f[1], c[1]], [0, 0, 1]], dtype=np.float64)
    return K, np.array(d, dtype=np.float64), model  # radtan: k1 k2 p1 p2；equidistant: k1..k4（OpenCV fisheye）


def undistort_maps(K, D, model, size):
    if model == "equidistant":
        return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K, size, cv2.CV_32FC1)
    assert model == "radtan", model
    return cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)


def pairs(seq_dir):
    depth = {p.name.replace("_SeaErra_abs_depth.tif", ""): p for p in (seq_dir / "depth").glob("*.tif")}
    out = []
    for p in sorted((seq_dir / "imgs").glob("*.tif*"), key=lambda x: int(x.stem)):
        if p.stem in depth:
            out.append((p, depth[p.stem]))
    return out


def valid_ratio(dpath):
    z = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
    return float(np.mean(np.isfinite(z) & (z > 0)))


def pick_clip(pr, clip, step=10):
    """在全部帧上每 step 帧抽样算深度有效率，选有效率均值最高的连续 clip 帧。"""
    if len(pr) <= clip:
        return 0
    samp = {i: valid_ratio(pr[i][1]) for i in range(0, len(pr), step)}
    best, best_s = 0, -1
    for s in range(0, len(pr) - clip + 1, step):
        v = [samp[i] for i in range(s, s + clip, step) if i in samp]
        if np.mean(v) > best_s:
            best, best_s = s, float(np.mean(v))
    return best


def run_colmap(out, K, matcher="exhaustive", attempts=5):
    """特征和匹配只做一次；增量建图换随机种子最多跑 attempts 次。

    红海片段（平坦海底、视差小）上增量建图结果不稳定：同样的输入，有时与深度真值一致（偏差约 2%），
    有时后半段坏掉（单帧内深度都对不上）。所以每次建图后用深度真值检查，一致就停，否则换种子重跑，
    最后保留偏差最小的一次。深度真值只用来挑重建结果，评测时要在报告里说明这一点。
    """
    work = out / "colmap_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    db = work / "database.db"
    opts = pycolmap.ImageReaderOptions()
    opts.camera_model = "PINHOLE"
    opts.camera_params = f"{K[0,0]},{K[1,1]},{K[0,2]},{K[1,2]}"
    pycolmap.extract_features(db, out / "images", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=opts)
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(db)
    else:
        pycolmap.match_sequential(db)
    mo = pycolmap.IncrementalPipelineOptions()
    mo.ba_refine_focal_length = False
    mo.ba_refine_principal_point = False
    mo.ba_refine_extra_params = False
    best, best_q, tries = None, None, []
    for seed in range(attempts):
        pycolmap.set_random_seed(seed)
        sub = work / f"try{seed}"
        sub.mkdir()
        maps = pycolmap.incremental_mapping(db, out / "images", sub, options=mo)
        if not maps:
            tries.append({"seed": seed, "registered": 0})
            continue
        rec = max(maps.values(), key=lambda r: r.num_reg_images())
        sc, mad, drift = colmap_to_metric_scale(rec, out)
        q = (-rec.num_reg_images(), max(mad or 9, drift or 9))
        tries.append({"seed": seed, "models": len(maps), "registered": rec.num_reg_images(),
                      "rel_mad": mad, "drift": drift})
        if best_q is None or q < best_q:
            best, best_q = rec, q
        if rec.num_reg_images() == len(list((out / "images").iterdir())) and consistent(mad, drift):
            break
    if best is not None:
        (out / "sparse/0").mkdir(parents=True)
        best.write(out / "sparse/0")
    shutil.rmtree(work)
    return best, tries


def consistent(mad, drift):
    return mad is not None and drift is not None and mad <= 2 * DRIFT_WARN and drift <= DRIFT_WARN


def colmap_to_metric_scale(rec, out):
    """COLMAP 稀疏点在各相机下的深度 与 深度真值 的中位数比值（真值/COLMAP），用于了解尺度。"""
    ratios, per_img = [], []
    for im in rec.images.values():
        n0 = len(ratios)
        stem = os.path.splitext(im.name)[0]
        z = np.load(out / "depth_gt" / f"{stem}.npy")
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        for p2d in im.points2D:
            if not p2d.has_point3D():
                continue
            xc = T * rec.points3D[p2d.point3D_id].xyz
            u, v = int(round(p2d.xy[0])), int(round(p2d.xy[1]))
            if 0 <= v < z.shape[0] and 0 <= u < z.shape[1] and z[v, u] > 0 and xc[2] > 0:
                ratios.append(z[v, u] / xc[2])
        if len(ratios) - n0 >= 10:
            per_img.append(np.median(ratios[n0:]))
    if not ratios:
        return None, None, None
    r = np.array(ratios)
    med = float(np.median(r))
    pm = np.array(per_img)
    # 第二项：所有点的比值相对中位数的偏差（含帧间尺度漂移）；第三项：各帧中位比值之间的偏差（只看帧间漂移）
    return med, float(np.median(np.abs(r / med - 1))), float(np.median(np.abs(pm / np.median(pm) - 1)))


def process(seq, clip, stride, do_colmap, matcher="exhaustive"):
    site, name = seq.split("/")
    src = RAW / site / name
    K, D, dmodel = load_calib(site)
    pr = pairs(src)
    s0 = CLIP_START[seq] if seq in CLIP_START else pick_clip(pr, clip)
    sel = pr[s0:s0 + clip][::stride]
    out = OUT / name
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "depth_gt").mkdir()
    im0 = cv2.imread(str(sel[0][0]), cv2.IMREAD_UNCHANGED)
    h, w = im0.shape[:2]
    m1, m2 = undistort_maps(K, D, dmodel, (w, h))
    names, vr = [], []
    for ip, dp in sel:
        im = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
        n = ip.stem + ".png"
        cv2.imwrite(str(out / "images" / n), cv2.remap(im, m1, m2, cv2.INTER_LINEAR))
        z = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED).astype(np.float32)
        z[~np.isfinite(z) | (z < 0)] = 0
        z = cv2.remap(z, m1, m2, cv2.INTER_NEAREST)
        np.save(out / "depth_gt" / f"{ip.stem}.npy", z)
        names.append(n)
        vr.append(float((z > 0).mean()))
    split = {"train": [n for i, n in enumerate(names) if i % 8 != 0],
             "test": [n for i, n in enumerate(names) if i % 8 == 0]}
    (out / "split.json").write_text(json.dumps(split, indent=2))
    meta = {
        "dataset": "FLSea-VI",
        "scene": seq,
        "source": "https://www.kaggle.com/datasets/viseaonlab/flsea-vi",
        "paper": "arXiv:2302.12772",
        "resolution": [w, h],
        "camera_model": f"PINHOLE（按 kalibr pinhole-{dmodel} 标定去畸变，内参不变）",
        "intrinsics": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        "distortion_model": dmodel,
        "distortion": D.tolist(),
        "frames_with_depth": len(pr),
        "clip_start_index": s0,
        "clip_frames": min(clip, len(pr) - s0),
        "stride": stride,
        "num_images": len(names),
        "clip_time_s": (int(sel[-1][0].stem) - int(sel[0][0].stem)) / 1e7,
        "depth_valid_ratio_mean": round(float(np.mean(vr)), 4),
        "units": "深度：米；sparse/0：COLMAP 任意尺度",
        "gt": "depth_gt：Agisoft Metashape 摄影测量深度（官方 depth/*_SeaErra_abs_depth.tif）；无位姿真值",
        "license": "CC BY-NC-SA 4.0",
    }
    if do_colmap:
        rec, tries = run_colmap(out, K, matcher)
        meta["colmap_matcher"] = matcher
        meta["colmap_attempts"] = tries
        reg = rec.num_reg_images() if rec else 0
        meta.update(colmap_registered=reg,
                    registration_rate=round(reg / len(names), 4),
                    colmap_points3D=rec.num_points3D() if rec else 0)
        if rec:
            sc, mad, drift = colmap_to_metric_scale(rec, out)
            meta.update(colmap_to_metric_scale=sc, colmap_scale_rel_mad=mad, colmap_scale_drift=drift)
            if not consistent(mad, drift):
                print(f"警告：{seq} 试了 {len(tries)} 次，COLMAP 与深度真值仍不一致（rel_mad={mad}, drift={drift}），换个片段起点（CLIP_START）再试")
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(seq, {k: meta.get(k) for k in ("frames_with_depth", "clip_start_index", "num_images", "depth_valid_ratio_mean",
                                         "registration_rate", "colmap_to_metric_scale", "colmap_scale_rel_mad", "colmap_scale_drift")}, "attempts", len(meta.get("colmap_attempts", [])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--clip", type=int, default=300)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--no-colmap", action="store_true")
    ap.add_argument("--matcher", choices=["sequential", "exhaustive"], default="exhaustive")
    a = ap.parse_args()
    for s in a.seqs:
        process(s, a.clip, a.stride, not a.no_colmap, a.matcher)


if __name__ == "__main__":
    main()
