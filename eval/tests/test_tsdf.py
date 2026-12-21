import numpy as np

from eval.mesh_metrics import chamfer_metrics, sample_surface
from eval.tsdf import fuse


def test_fuse_plane():
    # 平面 z = 2（世界系），相机在原点附近朝 +z，深度恒为 2 - cz
    k = {"width": 64, "height": 48, "fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0}
    depths, poses = {}, {}
    for i, cx in enumerate([-0.1, 0.0, 0.1]):
        w2c = np.eye(4)
        w2c[0, 3] = -cx
        poses[f"v{i}"] = w2c
        depths[f"v{i}"] = np.full((48, 64), 2.0, np.float32)
    mesh = fuse(depths, poses, k, {"voxel_size": 0.01, "sdf_trunc": 0.04, "depth_trunc": 5.0, "num_cluster": 1})
    v = np.asarray(mesh.vertices)
    assert len(v) > 100
    assert abs(np.median(v[:, 2]) - 2.0) < 0.01
    p = sample_surface(v, np.asarray(mesh.triangles), 0.01)
    gt = np.stack([p[:, 0], p[:, 1], np.full(len(p), 2.0)], 1)
    assert chamfer_metrics(p, gt)["chamfer_acc"] < 0.01
