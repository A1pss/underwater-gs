"""SOTRUE：raw -> processed，可重复运行。

raw/sotrue/ 下需要：
  turbid{0..5}_trial1_images.tar   图像包（https://s3.us-west-1.wasabisys.com/sotrue/...）
  repo/                            git clone https://gitlab.com/apl-ocean-engineering/public_datasets/sotrue
输出 processed/sotrue/turbid{l}_trial{t}/：
  images/        左目图像，按左目标定去畸变（保持原内参 K，PINHOLE），每 --stride 帧取一帧
  poses_gt.txt   电机编码器真值位姿（官方插值到图像时刻），转成 world-to-camera
  sparse/0/      用真值位姿三角化的 COLMAP 模型（米制），供 3DGS 系方法初始化；各浊度档位姿一致，
                 实验只受浊度影响、不受 SfM 失败影响
  sparse_sfm/0/  COLMAP 默认参数（SIFT + 顺序匹配 + 增量建图）的结果（若成功），注册率与误差记进 meta.json
  split.json     i % 8 == 0 为测试
  meta.json      浊度、帧数、COLMAP 注册率、与真值轨迹 Sim3 对齐的误差
各浊度档取同样的帧号，因为是同一条轨迹的重复，帧号相同的图像视角接近。
用法：python scripts/data/sotrue.py [--levels 0 1 2 3 4 5] [--trial 1] [--stride 3] [--no-colmap]
"""
import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import yaml
from scipy.spatial.transform import Rotation

DATA = Path(os.environ.get("UWGS_DATA", "/shares2/mingde/ip/data"))
RAW = DATA / "raw/sotrue"
REPO = RAW / "repo"
OUT = DATA / "processed/sotrue"
NTU = {0: 0, 1: 2, 2: 5, 3: 7, 4: 10, 5: 13}  # README 给的近似浊度


def load_calib(side="left"):
    c = yaml.safe_load(open(REPO / f"camera_calibrations/{side}_stereo_params.yaml"))
    K = np.array(c["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    D = np.array(c["distortion_coefficients"]["data"], dtype=np.float64)
    P = np.array(c["projection_matrix"]["data"], dtype=np.float64).reshape(3, 4)
    return K, D, P, (c["image_width"], c["image_height"])


def extract(name):
    d = RAW / name
    tar = RAW / f"{name}_images.tar"
    n_tar = None
    if d.exists():
        n_have = len(list((d / "left").glob("*.png")))
        with tarfile.open(tar) as t:
            n_tar = sum(1 for m in t.getmembers() if m.name.startswith(f"{name}/left/") and m.name.endswith(".png"))
        if n_have == n_tar:
            return d
    with tarfile.open(tar) as t:
        t.extractall(RAW)
    return d


def load_poses(name):
    """官方插值好的左目位姿：x y z qx qy qz qw，为左目相机在水池坐标系下的位姿（camera-to-world）。"""
    p = REPO / f"scripts/interpolated_image_poses/{name}/left_interpolated_timestamps.csv"
    rows = {}
    with open(p) as f:
        next(f)
        for line in f:
            s = line.split()
            rows[s[1]] = dict(t=float(s[0]), xyz=np.array(list(map(float, s[2:5]))),
                              q=np.array(list(map(float, s[5:9]))), method=s[9])
    return rows


def turbidity_during(t0, t1):
    v = []
    with open(REPO / "turbidity.csv") as f:
        next(f)
        for line in f:
            t, ntu = map(float, line.strip().split(","))
            if t0 <= t <= t1:
                v.append(ntu)
    return (float(np.median(v)), len(v)) if v else (None, 0)


def umeyama(src, dst):
    """求 s, R, t 使 dst ≈ s R src + t。"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def run_colmap(out, K, wh, gt_poses):
    """先做 SfM（记录注册率），再用同一数据库的特征匹配 + 真值位姿三角化出 sparse/0。"""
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
    maps = pycolmap.incremental_mapping(db, out / "images", work / "sfm", options=mo)
    best = max(maps.values(), key=lambda r: r.num_reg_images()) if maps else None
    if best is not None:
        (out / "sparse_sfm/0").mkdir(parents=True, exist_ok=True)
        best.write(out / "sparse_sfm/0")

    # 真值位姿模型：写成 COLMAP 文本格式（图像 id 与数据库一致），再三角化
    database = pycolmap.Database.open(str(db)) if hasattr(pycolmap.Database, "open") else pycolmap.Database(str(db))
    name2id = {im.name: im.image_id for im in database.read_all_images()}
    cam_id = database.read_all_cameras()[0].camera_id
    database.close()
    txt = work / "gt_model"
    txt.mkdir()
    (txt / "cameras.txt").write_text(f"{cam_id} PINHOLE {wh[0]} {wh[1]} {K[0,0]} {K[1,1]} {K[0,2]} {K[1,2]}\n")
    (txt / "points3D.txt").write_text("")
    with open(txt / "images.txt", "w") as f:
        for n, (qw, qx, qy, qz, tx, ty, tz) in gt_poses.items():
            f.write(f"{name2id[n]} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {cam_id} {n}\n\n")
    gt_rec = pycolmap.Reconstruction(str(txt))
    (out / "sparse/0").mkdir(parents=True, exist_ok=True)
    tri = pycolmap.triangulate_points(gt_rec, db, out / "images", out / "sparse/0", options=mo)
    shutil.rmtree(work)
    return best, len(maps), tri


def process(level, trial, stride, do_colmap):
    name = f"turbid{level}_trial{trial}"
    src = extract(name)
    poses = load_poses(name)
    K, D, _, wh = load_calib("left")
    frames = sorted(n for n in poses if poses[n]["method"] == "interpolation")
    frames = frames[::stride]
    out = OUT / name
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K, wh, cv2.CV_32FC1)
    for n in frames:
        im = cv2.imread(str(src / "left" / n), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(out / "images" / n), cv2.remap(im, m1, m2, cv2.INTER_LINEAR))
    gt_w2c = {}
    with open(out / "poses_gt.txt", "w") as f:
        f.write("# 文件名 qw qx qy qz tx ty tz（world-to-camera，编码器真值，单位米，水池任意原点）\n")
        for n in frames:
            Rcw = Rotation.from_quat(poses[n]["q"]).as_matrix()  # camera-to-world 的旋转
            Rwc = Rcw.T
            t = -Rwc @ poses[n]["xyz"]
            qx, qy, qz, qw = Rotation.from_matrix(Rwc).as_quat()
            gt_w2c[n] = (qw, qx, qy, qz, t[0], t[1], t[2])
            f.write(f"{n} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f}\n")
    split = {"train": [n for i, n in enumerate(frames) if i % 8 != 0],
             "test": [n for i, n in enumerate(frames) if i % 8 == 0]}
    (out / "split.json").write_text(json.dumps(split, indent=2))
    t0, t1 = poses[frames[0]]["t"], poses[frames[-1]]["t"]
    ntu, n_ntu = turbidity_during(t0, t1)
    meta = {
        "dataset": "SOTRUE",
        "scene": name,
        "source": "https://gitlab.com/apl-ocean-engineering/public_datasets/sotrue",
        "turbidity_level": level,
        "turbidity_ntu_nominal": NTU[level],
        "turbidity_ntu_measured_median": ntu,
        "turbidity_samples": n_ntu,
        "resolution": list(wh),
        "camera_model": "PINHOLE（左目 plumb_bob 去畸变，内参不变）",
        "intrinsics": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        "frames_total": len(poses),
        "stride": stride,
        "num_images": len(frames),
        "units": "米（编码器位姿）",
        "gt": "poses_gt.txt：WAVE 测试台电机编码器正运动学得到的左目位姿，官方按图像时间戳插值",
        "license": "见 SOTRUE 仓库",
    }
    if do_colmap:
        rec, n_models, tri = run_colmap(out, K, wh, gt_w2c)
        reg = rec.num_reg_images() if rec else 0
        meta.update(colmap_models=n_models, colmap_registered=reg,
                    registration_rate=round(reg / len(frames), 4),
                    colmap_points3D=rec.num_points3D() if rec else 0,
                    gtpose_points3D=tri.num_points3D(),
                    gtpose_mean_reproj_error=float(tri.compute_mean_reprojection_error()))
        if rec and reg >= 3:
            est, gt = [], []
            for im in rec.images.values():
                p = poses[im.name]
                est.append(im.projection_center())
                gt.append(p["xyz"])
            est, gt = np.array(est), np.array(gt)
            s, R, t = umeyama(est, gt)
            err = np.linalg.norm((s * (R @ est.T)).T + t - gt, axis=1)
            # 对齐后相机朝向与真值朝向之差：若真值的姿态轴与 COLMAP 相机轴约定不同，这里会是一个固定的大角度
            dang = []
            for im in rec.images.values():
                T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                Rcw_est = R @ T.rotation.matrix().T
                Rcw_gt = Rotation.from_quat(poses[im.name]["q"]).as_matrix()
                dang.append(Rotation.from_matrix(Rcw_gt.T @ Rcw_est).magnitude() * 180 / np.pi)
            meta.update(sim3_ate_rmse_m=float(np.sqrt((err ** 2).mean())), sim3_scale=float(s),
                        rot_diff_deg_median=float(np.median(dang)), rot_diff_deg_max=float(np.max(dang)))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(name, {k: meta.get(k) for k in ("num_images", "registration_rate", "gtpose_points3D", "gtpose_mean_reproj_error", "sim3_ate_rmse_m", "rot_diff_deg_median", "turbidity_ntu_measured_median")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--no-colmap", action="store_true")
    a = ap.parse_args()
    for l in a.levels:
        if not (RAW / f"turbid{l}_trial{a.trial}_images.tar").exists():
            print(f"turbid{l}_trial{a.trial} 图像包不存在，跳过")
            continue
        process(l, a.trial, a.stride, not a.no_colmap)


if __name__ == "__main__":
    main()
