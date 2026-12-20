"""位姿指标（docs/metrics.md 第 2 节）。

输入两份 poses.txt（每行 文件名 qw qx qy qz tx ty tz，world-to-camera），按文件名配对：
- reg_rate：估计中出现的参考帧数 / 参考帧数；
- ate_rmse：Umeyama Sim(3) 对齐相机中心后的位置 RMSE（参考轨迹单位）；
- rre_deg / rte_deg：所有帧对相对旋转误差、相对平移方向误差的平均（度），与对齐无关；
- auc5/15/30：VGGT 协议，每对取 max(旋转误差, 平移方向误差)，按 1° 直方图累积求平均。

相对位姿与角度误差的写法与 VGGT / Wat3R 官方 evaluate_pose.py 一致：
平移方向误差取 min(θ, 180°-θ)（官方实现如此，对方向符号不敏感）。

也可以直接读 COLMAP 的 images.bin / images.txt 作参考位姿（read_colmap_poses）。

命令行：
    python -m eval.pose_metrics --pred <poses.txt> --ref <poses.txt 或 sparse/0 目录> [--names a.png b.png ...]
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


# ----------------------------------------------------------------------------- 读写


def quat_t_to_mat(q, t):
    """q = (qw, qx, qy, qz)，返回 4x4 world-to-camera。"""
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    m[:3, 3] = t
    return m


def read_poses_txt(path) -> dict[str, np.ndarray]:
    poses = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        v = line.split()
        poses[v[0]] = quat_t_to_mat([float(x) for x in v[1:5]], [float(x) for x in v[5:8]])
    return poses


def write_poses_txt(path, poses: dict[str, np.ndarray], header="文件名 qw qx qy qz tx ty tz（world-to-camera）"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {header}\n")
        for name in sorted(poses):
            e = poses[name]
            qx, qy, qz, qw = Rotation.from_matrix(e[:3, :3]).as_quat()
            t = e[:3, 3]
            f.write(f"{name} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f}\n")


def read_colmap_poses(sparse_dir) -> dict[str, np.ndarray]:
    """读 COLMAP sparse 目录下的 images.bin（优先）或 images.txt。"""
    d = Path(sparse_dir)
    poses = {}
    if (d / "images.bin").exists():
        with open(d / "images.bin", "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                vals = struct.unpack("<idddddddi", f.read(64))
                name = b""
                c = f.read(1)
                while c != b"\x00":
                    name += c
                    c = f.read(1)
                (n2d,) = struct.unpack("<Q", f.read(8))
                f.read(24 * n2d)
                poses[name.decode()] = quat_t_to_mat(vals[1:5], vals[5:8])
    else:
        lines = [l for l in (d / "images.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
        for l in lines:
            v = l.split()
            if len(v) >= 10 and not _is_points2d(v):
                poses[v[9]] = quat_t_to_mat([float(x) for x in v[1:5]], [float(x) for x in v[5:8]])
    return poses


def _is_points2d(v):
    # images.txt 第二行是 x y id 三元组，长度为 3 的倍数且第 10 个字段是数字
    try:
        float(v[9])
        return True
    except ValueError:
        return False


def load_poses(path) -> dict[str, np.ndarray]:
    p = Path(path)
    if p.is_dir():
        return read_colmap_poses(p)
    return read_poses_txt(p)


# ----------------------------------------------------------------------------- 对齐与误差


def camera_centers(exts: np.ndarray) -> np.ndarray:
    R = exts[:, :3, :3]
    t = exts[:, :3, 3]
    return -np.einsum("nji,nj->ni", R, t)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale=True):
    """求 s, R, t 使 dst ≈ s R src + t（Umeyama 1991）。src, dst: [N,3]。"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def rotation_angle_deg(R_gt: np.ndarray, R_pred: np.ndarray, eps=1e-15) -> np.ndarray:
    """与官方 rotation_angle 等价：基于四元数内积，arccos(1-2(1-<q1,q2>^2))。"""
    q1 = Rotation.from_matrix(R_pred).as_quat()
    q2 = Rotation.from_matrix(R_gt).as_quat()
    loss = np.clip(1 - np.sum(q1 * q2, axis=1) ** 2, eps, None)
    return np.degrees(np.arccos(np.clip(1 - 2 * loss, -1, 1)))


def translation_angle_deg(t_gt: np.ndarray, t_pred: np.ndarray, eps=1e-15) -> np.ndarray:
    t_pred = t_pred / (np.linalg.norm(t_pred, axis=1, keepdims=True) + eps)
    t_gt = t_gt / (np.linalg.norm(t_gt, axis=1, keepdims=True) + eps)
    loss = np.clip(1.0 - np.sum(t_pred * t_gt, axis=1) ** 2, eps, None)
    err = np.degrees(np.arccos(np.clip(np.sqrt(1 - loss), -1, 1)))
    err[~np.isfinite(err)] = 1e6
    return np.minimum(err, np.abs(180 - err))


def relative_pose_errors(pred: np.ndarray, gt: np.ndarray):
    """所有 i<j 帧对：T_ij = T_i T_j^{-1}（与官方 build_pair_index + closed_form_inverse_se3 一致）。"""
    n = len(pred)
    i, j = np.triu_indices(n, k=1)
    rel_gt = gt[i] @ np.linalg.inv(gt[j])
    rel_pr = pred[i] @ np.linalg.inv(pred[j])
    r = rotation_angle_deg(rel_gt[:, :3, :3], rel_pr[:, :3, :3])
    t = translation_angle_deg(rel_gt[:, :3, 3], rel_pr[:, :3, 3])
    return r, t


def calculate_auc(r_err, t_err, threshold):
    m = np.maximum(r_err, t_err)
    hist, _ = np.histogram(m, bins=np.arange(threshold + 1))
    return float(np.mean(np.cumsum(hist.astype(float) / len(m))))


def evaluate(pred: dict[str, np.ndarray], ref: dict[str, np.ndarray], names=None) -> dict:
    """pred、ref：文件名 -> 4x4 w2c。names 给定时只在这些帧上评估（参考帧集合）。"""
    names = sorted(names if names is not None else ref)
    names = [n for n in names if n in ref]
    common = [n for n in names if n in pred]
    out = {"reg_rate": len(common) / max(len(names), 1), "num_frames": len(names)}
    if len(common) < 3:
        return out
    P = np.stack([pred[n] for n in common])
    G = np.stack([ref[n] for n in common])
    cp, cg = camera_centers(P), camera_centers(G)
    s, R, t = umeyama(cp, cg)
    aligned = (s * (R @ cp.T)).T + t
    out["ate_rmse"] = float(np.sqrt(np.mean(np.sum((aligned - cg) ** 2, axis=1))))
    # 参考轨迹尺度（相机中心到质心的平均距离），便于跨场景比较相对 ATE
    out["ref_traj_scale"] = float(np.mean(np.linalg.norm(cg - cg.mean(0), axis=1)))
    out["ate_rel"] = out["ate_rmse"] / max(out["ref_traj_scale"], 1e-12)
    r, tr = relative_pose_errors(P, G)
    out["rre_deg"] = float(np.mean(r))
    out["rte_deg"] = float(np.mean(tr))
    for th in (5, 15, 30):
        out[f"auc{th}"] = calculate_auc(r, tr, th)
    out["sim3_scale"] = s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="位姿指标")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", required=True, help="poses.txt 或 COLMAP sparse 目录")
    ap.add_argument("--names", nargs="*")
    a = ap.parse_args(argv)
    print(json.dumps(evaluate(load_poses(a.pred), load_poses(a.ref), a.names), indent=1))


if __name__ == "__main__":
    main()
