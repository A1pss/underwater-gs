"""统一 TSDF 融合（docs/metrics.md 第 3.2 节）：把任意方法的渲染深度与位姿融合成网格。

所有方法用同一套参数（体素大小、截断距离、深度截断），参数写在 configs/eval/tsdf_<dataset>.yaml：
    voxel_size: 0.004
    sdf_trunc: 0.016
    depth_trunc: 3.0
    num_cluster: 1        # 只保留最大的若干个连通块（0 = 不过滤）

输入：
    --depth  深度目录，<stem>.npy（相机系 z，与位姿同单位）
    --poses  poses.txt（文件名 qw qx qy qz tx ty tz，world-to-camera，eval/pose_metrics.py 的格式）
             或 COLMAP sparse 目录
    --intrinsics  JSON：{"width","height","fx","fy","cx","cy"}，或每张图一个（键为文件名）；
                  深度分辨率与之不同时按比例缩放内参
    --rgb    可选，彩色图目录（<stem>.png / .jpg），给网格上色

用法：
    python -m eval.tsdf --depth D --poses P --intrinsics K.json --config configs/eval/tsdf_dtu.yaml --out mesh.ply
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_config(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())


def fuse(depths: dict, w2cs: dict, intr, cfg: dict, rgbs: dict | None = None):
    import open3d as o3d

    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(cfg["voxel_size"]), sdf_trunc=float(cfg["sdf_trunc"]),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for name in sorted(depths):
        if name not in w2cs:
            continue
        d = np.asarray(depths[name], dtype=np.float32)
        h, w = d.shape
        k = intr[name] if isinstance(intr, dict) and name in intr else intr
        sx, sy = w / k["width"], h / k["height"]
        pin = o3d.camera.PinholeCameraIntrinsic(w, h, k["fx"] * sx, k["fy"] * sy, k["cx"] * sx, k["cy"] * sy)
        if rgbs is not None and name in rgbs:
            c = np.asarray(rgbs[name])
            if c.shape[:2] != (h, w):
                from PIL import Image
                c = np.asarray(Image.fromarray(c).resize((w, h), Image.BILINEAR))
            c = np.ascontiguousarray(c[..., :3]).astype(np.uint8)
        else:
            c = np.full((h, w, 3), 128, np.uint8)
        d = np.where(np.isfinite(d), d, 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(c), o3d.geometry.Image(d), depth_scale=1.0,
            depth_trunc=float(cfg["depth_trunc"]), convert_rgb_to_intensity=False)
        vol.integrate(rgbd, pin, np.asarray(w2cs[name], dtype=np.float64))
    mesh = vol.extract_triangle_mesh()
    nc = int(cfg.get("num_cluster", 0))
    if nc > 0 and len(mesh.triangles) > 0:
        tri_clusters, n_tri, _ = mesh.cluster_connected_triangles()
        tri_clusters, n_tri = np.asarray(tri_clusters), np.asarray(n_tri)
        keep = np.argsort(n_tri)[::-1][:nc]
        mesh.remove_triangles_by_mask(~np.isin(tri_clusters, keep))
        mesh.remove_unreferenced_vertices()
    return mesh


def main(argv=None):
    import open3d as o3d

    from eval.pose_metrics import load_poses

    ap = argparse.ArgumentParser(description="统一 TSDF 融合")
    ap.add_argument("--depth", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--rgb")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    depths = {p.stem: np.load(p) for p in sorted(Path(a.depth).glob("*.npy"))}
    poses = {Path(k).stem: v for k, v in load_poses(a.poses).items()}
    intr = json.loads(Path(a.intrinsics).read_text())
    if "fx" not in intr:
        intr = {Path(k).stem: v for k, v in intr.items()}
    rgbs = None
    if a.rgb:
        from PIL import Image
        rgbs = {}
        for p in sorted(Path(a.rgb).iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.stem in depths:
                rgbs[p.stem] = np.asarray(Image.open(p).convert("RGB"))
    mesh = fuse(depths, poses, intr, cfg, rgbs)
    o3d.io.write_triangle_mesh(a.out, mesh)
    print(f"{len(depths)} 张深度 → {a.out}（{len(mesh.vertices)} 顶点，{len(mesh.triangles)} 面），参数 {cfg}")


if __name__ == "__main__":
    main()
