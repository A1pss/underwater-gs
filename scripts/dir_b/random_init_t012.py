"""T012：SOTRUE turbid2（约 6 NTU）的真值位姿三角化只有 9 个点，PGSR 无法初始化。
仿照 T007（nerfstudio 的 random-init，初始点少于 1000 时启用），在相机中心均值周围 ±2 m 的立方体里均匀撒 10 万个灰色点，
写成 PGSR 视图的 sparse/points3D.txt 并删掉 points3D.bin 软链接（PGSR 每次都从 points3D.bin 重新生成 .ply，读不到 bin 时读 txt）。±2 m 只依据相机到场景的大致距离（约 1.3 m，取自 turbid1 的稀疏点），
不使用任何清水档的几何。

    python scripts/dir_b/random_init_t012.py <PGSR 视图目录>   # 如 outputs/T012/data/sotrue/turbid2_trial1
"""
import sys
from pathlib import Path

import numpy as np
import pycolmap

V = Path(sys.argv[1])
r = pycolmap.Reconstruction(str(V / "sparse"))
C = np.array([im.projection_center() for im in r.images.values()])
rng = np.random.default_rng(0)
xyz = C.mean(0) + rng.uniform(-2.0, 2.0, size=(100_000, 3))
p = V / "sparse" / "points3D.bin"
if p.is_symlink() or p.exists():
    p.unlink()
t = V / "sparse" / "points3D.txt"
with open(t, "w") as f:
    f.write("# 随机初始化（scripts/dir_b/random_init_t012.py）\n")
    for i, (x, y, z) in enumerate(xyz, 1):
        f.write(f"{i} {x:.6f} {y:.6f} {z:.6f} 128 128 128 0\n")
print(f"{len(xyz)} 个随机点 -> {t}")
