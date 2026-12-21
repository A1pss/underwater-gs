import numpy as np

from eval.mesh_metrics import chamfer_metrics, sample_surface, voxel_down


def plane(z=0.0, n=40):
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    v = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], 1)
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            f += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return v, np.array(f)


def test_self_chamfer_zero():
    v, f = plane()
    p, pn = sample_surface(v, f, 0.01, with_normals=True)
    m = chamfer_metrics(p, p, tau=0.005, pred_normals=pn, gt_normals=pn)
    assert m["chamfer"] == 0 and m["fscore"] == 1.0 and m["normal_err_deg"] < 0.01


def test_offset_plane_distance():
    v, f = plane()
    p = sample_surface(v, f, 0.01, seed=0)
    q = sample_surface(*plane(z=0.05), 0.01, seed=1)
    m = chamfer_metrics(q, p, tau=0.02)
    assert abs(m["chamfer"] - 0.05) < 0.005
    assert m["fscore"] == 0.0


def test_sampling_density_and_area():
    v, f = plane()
    p = sample_surface(v, f, 0.02)
    assert 0.5 * (1 / 0.02) ** 2 < len(p) < 1.5 * (1 / 0.02) ** 2
    assert np.abs(p[:, 2]).max() < 1e-9


def test_voxel_down_unique():
    pts = np.array([[0.0, 0, 0], [0.001, 0, 0], [0.5, 0, 0]])
    d, _ = voxel_down(pts, 0.01)
    assert len(d) == 2
