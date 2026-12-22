"""T012：SOTRUE turbid2（约 6 NTU）的真值位姿三角化只有 9 个点，PGSR 无法初始化。
仿照 T007（nerfstudio 的 random-init，初始点少于 1000 时启用），在相机中心均值周围 ±2 m 的立方体里均匀撒 10 万个灰色点，
写到 PGSR 视图的 sparse/points3D.ply（PGSR 优先读这个文件）。±2 m 只依据相机到场景的大致距离（约 1.3 m，取自 turbid1 的稀疏点），
不使用任何清水档的几何。

    python scripts/dir_b/random_init_t012.py <PGSR 视图目录>   # 如 outputs/T012/data/sotrue/turbid2_trial1
"""
import sys
from pathlib import Path

import numpy as np
import pycolmap
from plyfile import PlyData, PlyElement

V = Path(sys.argv[1])
r = pycolmap.Reconstruction(str(V / "sparse"))
C = np.array([im.projection_center() for im in r.images.values()])
rng = np.random.default_rng(0)
xyz = C.mean(0) + rng.uniform(-2.0, 2.0, size=(100_000, 3))
rgb = np.full((len(xyz), 3), 128, np.uint8)
dt = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
el = np.empty(len(xyz), dtype=dt)
el["x"], el["y"], el["z"] = xyz.T
el["nx"] = el["ny"] = el["nz"] = 0
el["red"], el["green"], el["blue"] = rgb.T
p = V / "sparse" / "points3D.ply"
if p.is_symlink() or p.exists():
    p.unlink()
PlyData([PlyElement.describe(el, "vertex")]).write(str(p))
print(f"{len(xyz)} 个随机点 -> {p}")
