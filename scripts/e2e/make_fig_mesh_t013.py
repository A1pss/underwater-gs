"""图 6-2：DTU-Water L3 网格对比。TSDF 网格（真值坐标系）从同一个真值相机做光线投射，按表面法向着灰度（CPU，不用显卡）。

    python scripts/e2e/make_fig_mesh_t013.py    ->  reports/figs/T013_mesh.jpg
每格标出该网格的 Chamfer（mm）。最左列为带水输入图。
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.pose_metrics import load_poses  # noqa: E402

SCANS, VIEW = [24, 37], "0017"
COLS = [("GT pose\nPGSR", "T010", "pgsr"), ("GT pose\nWaterSplatting", "T010", "ws"), ("GT pose\nUW-PGSR", "T011", "B6"),
        ("COLMAP\nPGSR", "T013", "colmap_B0"), ("COLMAP\nUW-PGSR", "T013", "colmap_B6"), ("DA3\nUW-PGSR", "T013", "da3_B6")]


def shade(mesh_path, K, w2c, W, H):
    m = o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(mesh_path)))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(m)
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(K), o3d.core.Tensor(w2c), W, H)
    r = sc.cast_rays(rays)
    n = r["primitive_normals"].numpy()
    hit = np.isfinite(r["t_hit"].numpy())
    d = rays.numpy()[..., 3:]
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    c = 0.2 + 0.75 * np.abs((n * d).sum(-1))
    return np.where(hit, c, 1.0)


fig, ax = plt.subplots(len(SCANS), len(COLS) + 1, figsize=(2.0 * (len(COLS) + 1), 1.75 * len(SCANS)), dpi=200)
for i, sc in enumerate(SCANS):
    name = f"scan{sc}_L3"
    S = ROOT / "data/processed/dtu_water" / name
    w2c = {Path(k).stem: v for k, v in load_poses(S / "sparse/0").items()}[VIEW]
    k = json.loads((ROOT / "outputs/T011" / name / "B6/train/intrinsics.json").read_text())[VIEW]
    K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
    ax[i, 0].imshow(Image.open(S / "images" / f"{VIEW}.png"))
    ax[i, 0].set_ylabel(name, fontsize=8)
    for j, (lab, task, v) in enumerate(COLS, 1):
        d = ROOT / "outputs" / task / name / v
        ax[i, j].imshow(shade(d / "train/mesh_tsdf.ply", K, w2c, k["width"], k["height"]), cmap="gray", vmin=0, vmax=1)
        ch = json.loads((d / "metrics.json").read_text())["metrics"]["chamfer"]
        ax[i, j].set_xlabel(f"{ch:.2f} mm", fontsize=8)
        if i == 0:
            ax[i, j].set_title(lab, fontsize=8)
ax[0, 0].set_title("input (L3)", fontsize=8)
for x in ax.flat:
    x.set_xticks([]); x.set_yticks([])
    for s in x.spines.values():
        s.set_visible(False)
fig.tight_layout(pad=0.4)
fig.savefig(ROOT / "reports/figs/T013_mesh.jpg")
