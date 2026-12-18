"""FLSea-VI：raw -> processed，可重复运行。

raw/flsea_vi/<site>/<seq>/{imgs,depth}/ 由 scripts/data/download_flsea.py 下载。
每个序列取一段连续片段（默认 300 帧、隔 2 帧取 1 帧，即 150 张、约 30 秒），选深度有效像素比例最高的一段。
输出 processed/flsea_vi/<seq>/：
  images/     按 kalibr 标定（pinhole + radtan）去畸变的图像，内参不变（PINHOLE）
  depth_gt/   同样去畸变（最近邻）的深度 .npy，float32，单位米（Metashape 摄影测量），无效处为 0
  sparse/0/   COLMAP 默认参数（SIFT + 顺序匹配 + 增量建图，固定内参）的结果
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


def load_calib(site):
    txt = next((RAW / site / "calibration").glob("*kalibr-results*.txt")).read_text()
    cam = txt[txt.index("\ncam0\n"):]
    f = list(map(float, re.search(r"Focal length: \[([^\]]+)\]", cam).group(1).split(",")))
    c = list(map(float, re.search(r"Principal point: \[([^\]]+)\]", cam).group(1).split(",")))
    d = list(map(float, re.search(r"Distortion coefficients: \[([^\]]+)\]", cam).group(1).split(",")))
    K = np.array([[f[0], 0, c[0]], [0, f[1], c[1]], [0, 0, 1]], dtype=np.float64)
    return K, np.array(d, dtype=np.float64)  # radtan: k1 k2 p1 p2（与 OpenCV 顺序一致）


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


def run_colmap(out, K):
    work = out / "colmap_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    db = work / "database.db"
    opts = pycolmap.ImageReaderOptions()
    opts.camera_model = "PINHOLE"
    opts.camera_params = f"{K[0,0]},{K[1,1]},{K[0,2]},{K[1,2]}"
    pycolmap.extract_features(db, out / "images", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=opts)
    pycolmap.match_sequential(db)
    mo = pycolmap.IncrementalPipelineOptions()
    mo.ba_refine_focal_length = False
    mo.ba_refine_principal_point = False
    mo.ba_refine_extra_params = False
    maps = pycolmap.incremental_mapping(db, out / "images", work, options=mo)
    best = max(maps.values(), key=lambda r: r.num_reg_images()) if maps else None
    if best is not None:
        (out / "sparse/0").mkdir(parents=True)
        best.write(out / "sparse/0")
    shutil.rmtree(work)
    return best, len(maps)


def colmap_to_metric_scale(rec, out):
    """COLMAP 稀疏点在各相机下的深度 与 深度真值 的中位数比值（真值/COLMAP），用于了解尺度。"""
    ratios = []
    for im in rec.images.values():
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
    if not ratios:
        return None, None
    r = np.array(ratios)
    med = float(np.median(r))
    return med, float(np.median(np.abs(r / med - 1)))


def process(seq, clip, stride, do_colmap):
    site, name = seq.split("/")
    src = RAW / site / name
    K, D = load_calib(site)
    pr = pairs(src)
    s0 = pick_clip(pr, clip)
    sel = pr[s0:s0 + clip][::stride]
    out = OUT / name
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "depth_gt").mkdir()
    im0 = cv2.imread(str(sel[0][0]), cv2.IMREAD_UNCHANGED)
    h, w = im0.shape[:2]
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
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
        "camera_model": "PINHOLE（kalibr pinhole-radtan 去畸变，内参不变）",
        "intrinsics": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        "distortion_radtan": D.tolist(),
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
        rec, n_models = run_colmap(out, K)
        reg = rec.num_reg_images() if rec else 0
        meta.update(colmap_models=n_models, colmap_registered=reg,
                    registration_rate=round(reg / len(names), 4),
                    colmap_points3D=rec.num_points3D() if rec else 0)
        if rec:
            sc, mad = colmap_to_metric_scale(rec, out)
            meta.update(colmap_to_metric_scale=sc, colmap_scale_rel_mad=mad)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(seq, {k: meta.get(k) for k in ("frames_with_depth", "clip_start_index", "num_images", "depth_valid_ratio_mean",
                                         "registration_rate", "colmap_to_metric_scale", "colmap_scale_rel_mad")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    ap.add_argument("--clip", type=int, default=300)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--no-colmap", action="store_true")
    a = ap.parse_args()
    for s in a.seqs:
        process(s, a.clip, a.stride, not a.no_colmap)


if __name__ == "__main__":
    main()
