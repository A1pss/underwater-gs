"""T010：一个运行的统一评测（深度 + 几何）。渲染指标另由 eval.run_eval 算。

    python scripts/bench/eval_t010.py --run <运行目录> --scene <dtu_water 场景目录，如 data/processed/dtu_water/scan24_L2>

读 <run>/test/{depth,renders} 与 <run>/train/{depth,intrinsics.json}（由 export_gs.py 或 export_watersplatting.py 写出），
1. 深度：测试视角渲染深度对 <scene>/depth_gt（只在真值像素上），不做尺度对齐（位姿是真值，单位一致），
   AbsRel、δ<1.25、RMSE（RMSE 换算成毫米）；
2. 几何：训练视角渲染深度乘物体掩膜后，用真值位姿（<scene>/sparse/0）与 configs/eval/tsdf_dtu.yaml 统一融合，
   再按 DTU 官方口径算 Chamfer（eval.mesh_metrics.dtu_chamfer）。
结果合并写入 <run>/metrics.json 的 metrics（depth_absrel、depth_delta1、depth_rmse_mm、chamfer、chamfer_acc、chamfer_comp）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval import tsdf
from eval.mesh_metrics import dtu_chamfer
from eval.pose_metrics import load_poses

REPO = Path(__file__).resolve().parents[2]


def resize_nn(x: np.ndarray, hw) -> np.ndarray:
    if x.shape == tuple(hw):
        return x
    return np.asarray(Image.fromarray(x.astype(np.float32)).resize((hw[1], hw[0]), Image.NEAREST))


def obj_mask(scene: Path, names: list[str]) -> dict[str, np.ndarray]:
    """物体掩膜：processed/dtu/<scan>/images 的 alpha（mask/ 目录文件名是三位数，图像是四位数，按排序位置对应）。"""
    src = (scene / "sparse").resolve().parent   # processed/dtu/<scan>
    out = {}
    for n in names:
        a = np.asarray(Image.open(src / "images" / f"{n}.png"))
        out[n] = a[..., 3] > 127
    return out


def depth_metrics(pred_dir: Path, gt_dir: Path, scale_mm: float) -> dict:
    absrel, d1, se, n = [], [], 0.0, 0
    for p in sorted(pred_dir.glob("*.npy")):
        g = np.load(gt_dir / p.name)
        d = resize_nn(np.load(p), g.shape)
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
    cams = np.load(scene / "cameras.npz")
    scale_mm = float(cams["scale_mat_0"][0, 0])
    res = {}
    res.update(depth_metrics(run / "test" / "depth", scene / "depth_gt", scale_mm))
    # 几何
    tr = run / "train"
    depths = {p.stem: np.load(p) for p in sorted((tr / "depth").glob("*.npy"))}
    masks = obj_mask(scene, list(depths))
    for n, d in depths.items():
        m = resize_nn(masks[n].astype(np.float32), d.shape) > 0.5
        depths[n] = np.where(m & np.isfinite(d), d, 0).astype(np.float32)
    poses = {Path(k).stem: v for k, v in load_poses(scene / "sparse" / "0").items()}
    intr = json.loads((tr / "intrinsics.json").read_text())
    mesh = tsdf.fuse(depths, poses, intr, tsdf.load_config(a.config))
    import open3d as o3d
    mp = tr / "mesh_tsdf.ply"
    o3d.io.write_triangle_mesh(str(mp), mesh)
    g = dtu_chamfer(str(mp), str((scene / "sparse").resolve().parent))
    res.update({k: g[k] for k in ["chamfer", "chamfer_acc", "chamfer_comp"]})
    # 合并写 metrics.json
    mj = run / "metrics.json"
    m = json.loads(mj.read_text()) if mj.exists() else {}
    m.setdefault("metrics", {}).update(res)
    m.setdefault("eval_info", {})["geometry"] = {
        "tsdf_config": a.config, "depth_source": "训练视角渲染深度 × 物体掩膜", "poses": "真值（sparse/0）",
        "protocol": "DTU 官方口径（eval.mesh_metrics.dtu_chamfer）", "depth_align": "none"}
    mj.write_text(json.dumps(m, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
