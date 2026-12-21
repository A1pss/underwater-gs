"""网格 / 点云几何指标（docs/metrics.md 第 3.2 节）：Chamfer（准确度、完整度、平均）、F-score@τ、法向误差。

通用口径：
    在预测网格与真值网格表面按面积均匀采样（点间距约 density），体素下采样到 density，
    准确度 acc = 预测点到真值点的平均最近距离，完整度 comp = 真值点到预测点的平均最近距离，
    chamfer = (acc + comp) / 2；F-score@τ = 2PR/(P+R)，P = 预测点中距真值 < τ 的比例，R 反之；
    法向误差 = 预测点法向与最近真值点法向夹角（取 0~90°，不分正反面）的平均。
    可选 max_dist：只对小于它的距离求平均（DTU 官方做法，剔除离群点）。

DTU 口径（dtu_chamfer，与 2DGS / PGSR 自带的 DTUeval-python 对齐）：
    1. 用每张图的物体掩膜（膨胀半径 24 像素）裁剪网格：顶点在所有能看到它的视角中都落在掩膜内才保留；
    2. 坐标乘 cameras.npz 的 scale_mat 回到毫米；
    3. 预测点：表面采样（间距 0.2 mm）后，只保留 ObsMask 观测体素内的点；
    4. 真值点：stl 点云中地平面以上的点；
    5. 距离 > 20 mm 的不计入平均。
    与官方的差别：官方在三角形上按规则网格采样、用逐点半径去重（且先随机打乱，结果不确定）；这里用按面积随机
    均匀采样（固定种子）+ 体素下采样，速度快且结果可复现。差异在 T005 报告里量化。

用法：
    python -m eval.mesh_metrics --pred mesh.ply --gt gt.ply [--density 0.01] [--tau 0.05] [--max-dist ...]
    python -m eval.mesh_metrics --dtu --pred mesh.ply --scan-dir data/processed/dtu/scan24 [--gt-dir <官方真值目录>]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- 采样
def sample_surface(vertices: np.ndarray, faces: np.ndarray, density: float, seed: int = 0, with_normals=False):
    """按面积均匀采样，点数 ≈ 总面积 / density²（再体素下采样到 density），并保留全部顶点。"""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 0
    tri, cross, area = tri[keep], cross[keep], area[keep]
    fn = cross / (np.linalg.norm(cross, axis=1, keepdims=True) + 1e-12)
    n = int(np.ceil(area.sum() / density ** 2 * 2.0))  # 2 倍过采样，再体素下采样
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tri), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * tri[idx, 0] + (s * (1 - r2))[:, None] * tri[idx, 1] + (s * r2)[:, None] * tri[idx, 2]
    nrm = fn[idx]
    pts, nrm = voxel_down(pts, density, nrm)
    return (pts, nrm) if with_normals else pts


def voxel_down(pts: np.ndarray, size: float, normals: np.ndarray | None = None):
    """每个体素保留一个点（第一个）。"""
    key = np.floor(pts / size).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first.sort()
    return pts[first], (None if normals is None else normals[first])


# ---------------------------------------------------------------- 指标
def chamfer_metrics(pred: np.ndarray, gt: np.ndarray, max_dist: float | None = None, tau: float | None = None,
                    pred_normals=None, gt_normals=None, gt_comp: np.ndarray | None = None,
                    pred_comp: np.ndarray | None = None) -> dict:
    """pred、gt：[N,3]。gt_comp / pred_comp 允许完整度用不同的点集（DTU：真值用地平面以上的点，预测用未经
    ObsMask 过滤的点）；不给时与准确度用同一组点。"""
    gt_c = gt if gt_comp is None else gt_comp
    pr_c = pred if pred_comp is None else pred_comp
    d_p2g, i_p2g = cKDTree(gt).query(pred, k=1, workers=-1)
    d_g2p, _ = cKDTree(pr_c).query(gt_c, k=1, workers=-1)
    if max_dist is not None:
        acc = float(d_p2g[d_p2g < max_dist].mean())
        comp = float(d_g2p[d_g2p < max_dist].mean())
    else:
        acc, comp = float(d_p2g.mean()), float(d_g2p.mean())
    out = {"chamfer_acc": acc, "chamfer_comp": comp, "chamfer": (acc + comp) / 2,
           "num_pred_points": int(len(pred)), "num_gt_points": int(len(gt_c))}
    if tau is not None:
        p = float((d_p2g < tau).mean())
        r = float((d_g2p < tau).mean())
        out.update({"precision": p, "recall": r, "fscore": 0.0 if p + r == 0 else 2 * p * r / (p + r), "tau": tau})
    if pred_normals is not None and gt_normals is not None:
        cos = np.abs((pred_normals * gt_normals[i_p2g]).sum(-1)).clip(0, 1)
        out["normal_err_deg"] = float(np.degrees(np.arccos(cos)).mean())
    return out


def load_mesh(path):
    import trimesh
    m = trimesh.load(path, process=False)
    if isinstance(m, trimesh.Scene):
        m = m.dump(concatenate=True)
    return m


def load_points(path, density, seed=0, with_normals=False):
    """网格 → 表面采样；点云 → 直接读（体素下采样到 density）。"""
    import trimesh
    m = trimesh.load(path, process=False)
    if isinstance(m, trimesh.PointCloud) or not hasattr(m, "faces") or len(getattr(m, "faces", [])) == 0:
        pts = np.asarray(m.vertices, dtype=np.float64)
        pts, _ = voxel_down(pts, density)
        return (pts, None) if with_normals else pts
    if isinstance(m, trimesh.Scene):
        m = m.dump(concatenate=True)
    return sample_surface(m.vertices, m.faces, density, seed, with_normals)


# ---------------------------------------------------------------- DTU
def dtu_cull_mesh(mesh, scan_dir: Path, dilate_px: int = 24):
    """按 2DGS / PGSR 的 cull_scan：顶点投影到每个视角，落在图像外的视角不参与判定，
    在所有能看到它的视角里都落在（膨胀后的）掩膜内才保留。返回毫米坐标的 trimesh。"""
    import cv2
    from scipy.ndimage import binary_dilation
    from skimage.morphology import disk

    scan_dir = Path(scan_dir)
    cams = np.load(scan_dir / "cameras.npz")
    n = len(sorted(glob.glob(str(scan_dir / "images" / "*.png"))))
    masks = sorted(glob.glob(str(scan_dir / "mask" / "*.png")))
    v = np.asarray(mesh.vertices, dtype=np.float64)
    vh = np.concatenate([v, np.ones((len(v), 1))], 1)
    keep = np.ones(len(v), dtype=bool)
    se = disk(dilate_px)
    for i in range(n):
        P = (cams[f"world_mat_{i}"] @ cams[f"scale_mat_{i}"])[:3, :4]
        mk = cv2.imread(masks[i])[:, :, 0].astype(np.float32) / 256.0
        mk = binary_dilation(mk, se)
        H, W = mk.shape
        uvw = vh @ P.T
        uv = uvw[:, :2] / (uvw[:, 2:3] + 1e-6)
        # 官方：像素坐标归一化到 [-1,1]（除以 W-1、H-1，align_corners=True），nearest 采样
        x = np.rint(uv[:, 0]).astype(np.int64)
        y = np.rint(uv[:, 1]).astype(np.int64)
        valid = (uv[:, 0] > 0) & (uv[:, 0] < W - 1) & (uv[:, 1] > 0) & (uv[:, 1] < H - 1)
        inside = np.zeros(len(v), dtype=bool)
        inside[valid] = mk[y[valid], x[valid]]
        keep &= inside | ~valid
    face_keep = keep[mesh.faces].all(axis=1)
    m = mesh.copy()
    m.update_faces(face_keep)
    m.remove_unreferenced_vertices()
    s = cams["scale_mat_0"]
    m.vertices = m.vertices * s[0, 0] + s[:3, 3][None]
    return m


def dtu_chamfer(mesh_path, scan_dir, gt_dir=None, density=0.2, patch=60.0, max_dist=20.0, seed=0, cull=True):
    """DTU 官方口径的 Chamfer（毫米）。gt_dir 下需有 ObsMask<id>_10.mat、Plane<id>.mat、stl<id:03>_total.ply
    （默认为 <scan_dir>/gt）。"""
    from scipy.io import loadmat
    import trimesh

    scan_dir = Path(scan_dir)
    sid = int(scan_dir.name.replace("scan", ""))
    gt_dir = Path(gt_dir) if gt_dir else scan_dir / "gt"
    mesh = load_mesh(mesh_path)
    if cull:
        mesh = dtu_cull_mesh(mesh, scan_dir)
    pts = sample_surface(mesh.vertices, mesh.faces, density, seed)
    pts = np.concatenate([pts, np.asarray(mesh.vertices)], 0)
    pts, _ = voxel_down(pts, density)
    om = loadmat(gt_dir / f"ObsMask{sid}_10.mat")
    obs, bb, res = om["ObsMask"], om["BB"].astype(np.float64), float(om["Res"])
    inb = ((pts >= bb[:1] - patch) & (pts < bb[1:] + patch * 2)).all(1)
    data_in = pts[inb]
    g = np.rint((data_in - bb[:1]) / res).astype(np.int64)
    gin = ((g >= 0) & (g < np.array(obs.shape)[None])).all(1)
    in_obs = obs[g[gin, 0], g[gin, 1], g[gin, 2]].astype(bool)
    data_obs = data_in[gin][in_obs]
    stl = np.asarray(trimesh.load(gt_dir / f"stl{sid:03d}_total.ply", process=False).vertices, dtype=np.float64)
    plane = loadmat(gt_dir / f"Plane{sid}.mat")["P"].reshape(1, 4)
    above = (np.concatenate([stl, np.ones((len(stl), 1))], 1) * plane).sum(1) > 0
    m = chamfer_metrics(data_obs, stl, max_dist=max_dist, gt_comp=stl[above], pred_comp=data_in)
    m.update({"protocol": "dtu", "density_mm": density, "max_dist_mm": max_dist, "culled": cull})
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description="网格几何指标")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt")
    ap.add_argument("--dtu", action="store_true")
    ap.add_argument("--scan-dir")
    ap.add_argument("--gt-dir")
    ap.add_argument("--density", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--max-dist", type=float, default=None)
    ap.add_argument("--no-cull", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.dtu:
        m = dtu_chamfer(a.pred, a.scan_dir, a.gt_dir, density=a.density or 0.2,
                        max_dist=a.max_dist or 20.0, cull=not a.no_cull)
    else:
        d = a.density or 0.01
        p, pn = load_points(a.pred, d, with_normals=True)
        g, gn = load_points(a.gt, d, with_normals=True)
        m = chamfer_metrics(p, g, max_dist=a.max_dist, tau=a.tau, pred_normals=pn, gt_normals=gn)
        m["density"] = d
    print(json.dumps(m, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
