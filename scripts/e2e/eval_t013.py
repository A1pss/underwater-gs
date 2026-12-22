"""T013：端到端运行的深度、几何、位姿评测（位姿不是真值，先用 Sim(3) 换到真值坐标系）。渲染指标另由 eval.run_eval 算。

    python scripts/e2e/eval_t013.py --run <运行目录> --scene data/processed/dtu_water/<scene>

1. 对齐：训练视角的预测相机中心（<run>/train/poses.txt）与真值（<scene>/sparse/0）做 Umeyama Sim(3)：X_gt = s R X + t。
   只用训练视角求对齐，测试视角不参与；
2. 深度：测试视角渲染深度 × s 对 depth_gt，指标同 T010（AbsRel、δ<1.25、RMSE 毫米）；
3. 几何：训练视角渲染深度 × s × 物体掩膜，用换到真值坐标系的预测位姿（R' = R_c Rᵀ，t' = s t_c − R_c Rᵀ t）
   与 configs/eval/tsdf_dtu.yaml 融合，按 DTU 官方口径算 Chamfer；
4. 位姿：全部有位姿的视角对真值的 ATE（相对轨迹尺度）、RRE、RTE、AUC@5/15/30（eval.pose_metrics.evaluate）。
结果合并写进 <run>/metrics.json 的 metrics。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "bench"))
from eval import tsdf  # noqa: E402
from eval.mesh_metrics import dtu_chamfer  # noqa: E402
from eval.pose_metrics import camera_centers, evaluate, load_poses, umeyama  # noqa: E402
from eval_t010 import obj_mask, resize_nn  # noqa: E402


def depth_metrics(pred_dir: Path, gt_dir: Path, scale_mm: float, s: float) -> dict:
    absrel, d1, se, n = [], [], 0.0, 0
    for p in sorted(pred_dir.glob("*.npy")):
        g = np.load(gt_dir / p.name)
        d = resize_nn(np.load(p) * s, g.shape)
        m = (g > 0) & np.isfinite(d) & (d > 0)
        if not m.any():
            continue
        r = np.abs(d[m] - g[m]) / g[m]
        absrel.append(r.mean())
        d1.append((np.maximum(d[m] / g[m], g[m] / d[m]) < 1.25).mean())
        se += float((((d[m] - g[m]) * scale_mm) ** 2).sum()); n += int(m.sum())
    return {"depth_absrel": float(np.mean(absrel)), "depth_delta1": float(np.mean(d1)),
            "depth_rmse_mm": float(np.sqrt(se / max(n, 1))), "depth_views": len(absrel)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config", default=str(REPO / "configs/eval/tsdf_dtu.yaml"))
    a = ap.parse_args()
    run, scene = Path(a.run), Path(a.scene)
    scale_mm = float(np.load(scene / "cameras.npz")["scale_mat_0"][0, 0])
    gt = {Path(k).stem: v for k, v in load_poses(scene / "sparse" / "0").items()}
    tr_p = {Path(k).stem: v for k, v in load_poses(run / "train" / "poses.txt").items()}
    te_p = {Path(k).stem: v for k, v in load_poses(run / "test" / "poses.txt").items()}
    names = sorted(set(tr_p) & set(gt))
    s, R, t = umeyama(camera_centers(np.stack([tr_p[n] for n in names])),
                      camera_centers(np.stack([gt[n] for n in names])), with_scale=True)
    res = {"sim3_scale": float(s)}
    res.update(depth_metrics(run / "test" / "depth", scene / "depth_gt", scale_mm, s))
    allp = {**tr_p, **te_p}
    ev = evaluate(allp, gt)
    res.update({f"pose_{k}": float(v) for k, v in ev.items() if k in
                ("reg_rate", "ate_rel", "rre_deg", "rte_deg", "auc5", "auc15", "auc30")})
    # 几何
    tr = run / "train"
    depths = {p.stem: np.load(p) * s for p in sorted((tr / "depth").glob("*.npy"))}
    masks = obj_mask(scene, list(depths))
    for n, d in depths.items():
        m = resize_nn(masks[n].astype(np.float32), d.shape) > 0.5
        depths[n] = np.where(m & np.isfinite(d), d, 0).astype(np.float32)
    poses = {}
    for n in depths:
        T = tr_p[n]
        Rc, tc = T[:3, :3], T[:3, 3]
        P = np.eye(4)
        P[:3, :3] = Rc @ R.T
        P[:3, 3] = s * tc - Rc @ R.T @ t
        poses[n] = P
    intr = json.loads((tr / "intrinsics.json").read_text())
    mesh = tsdf.fuse(depths, poses, intr, tsdf.load_config(a.config))
    import open3d as o3d
    mp = tr / "mesh_tsdf.ply"
    o3d.io.write_triangle_mesh(str(mp), mesh)
    g = dtu_chamfer(str(mp), str((scene / "sparse").resolve().parent))
    res.update({k: g[k] for k in ["chamfer", "chamfer_acc", "chamfer_comp"]})
    mj = run / "metrics.json"
    m = json.loads(mj.read_text()) if mj.exists() else {}
    m.setdefault("metrics", {}).update(res)
    m.setdefault("eval_info", {})["geometry"] = {
        "tsdf_config": a.config, "depth_source": "训练视角渲染深度 × s × 物体掩膜",
        "poses": "预测位姿经训练视角相机中心 Sim(3) 换到真值坐标系", "protocol": "DTU 官方口径（eval.mesh_metrics.dtu_chamfer）"}
    mj.write_text(json.dumps(m, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
