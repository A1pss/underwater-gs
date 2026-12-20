import numpy as np
from scipy.spatial.transform import Rotation

from eval import pose_metrics as pm


def random_traj(n=20, seed=0):
    rng = np.random.default_rng(seed)
    poses = {}
    for i in range(n):
        c2w = np.eye(4)
        c2w[:3, :3] = Rotation.from_rotvec(rng.normal(scale=0.3, size=3)).as_matrix()
        c2w[:3, 3] = [i * 0.1, np.sin(i * 0.3), rng.normal(scale=0.05)]
        poses[f"{i:03d}.png"] = np.linalg.inv(c2w)
    return poses


def apply_sim3_to_world(poses, s, R, t):
    """世界坐标 X' = s R X + t 下的新 w2c。"""
    out = {}
    for k, w2c in poses.items():
        c2w = np.linalg.inv(w2c)
        c2 = np.eye(4)
        c2[:3, :3] = R @ c2w[:3, :3]
        c2[:3, 3] = s * R @ c2w[:3, 3] + t
        out[k] = np.linalg.inv(c2)
    return out


def test_identity():
    p = random_traj()
    r = pm.evaluate(p, p)
    assert r["reg_rate"] == 1.0
    assert r["ate_rmse"] < 1e-9
    assert r["rre_deg"] < 1e-4 and r["rte_deg"] < 1e-4
    assert abs(r["auc30"] - 1.0) < 1e-9


def test_sim3_invariance():
    p = random_traj()
    R = Rotation.from_rotvec([0.4, -1.0, 2.0]).as_matrix()
    q = apply_sim3_to_world(p, 3.7, R, np.array([5.0, -2.0, 1.0]))
    r = pm.evaluate(q, p)
    assert r["ate_rmse"] < 1e-7
    assert r["rre_deg"] < 1e-4 and r["rte_deg"] < 1e-4
    assert abs(r["sim3_scale"] - 1 / 3.7) < 1e-6


def test_umeyama_recovers():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 3))
    R = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
    y = 2.0 * x @ R.T + [1, 2, 3]
    s, R2, t = pm.umeyama(x, y)
    assert abs(s - 2.0) < 1e-9 and np.allclose(R2, R) and np.allclose(t, [1, 2, 3])


def test_missing_frames_and_noise():
    p = random_traj()
    q = dict(p)
    q.pop("000.png")
    k = "005.png"
    c2w = np.linalg.inv(q[k])
    c2w[:3, :3] = Rotation.from_rotvec([0, 0, np.radians(10)]).as_matrix() @ c2w[:3, :3]
    q[k] = np.linalg.inv(c2w)
    r = pm.evaluate(q, p)
    assert abs(r["reg_rate"] - 19 / 20) < 1e-12
    assert r["rre_deg"] > 0.5
    assert r["auc30"] < 1.0


def test_auc_matches_reference_formula():
    r = np.array([1.0, 2.5, 40.0, 7.0])
    t = np.array([0.5, 3.5, 1.0, 29.5])
    # 手算：max = [1, 3.5, 40, 29.5]；阈值 30 的 1° 直方图累计比例的均值
    m = np.maximum(r, t)
    expect = np.mean([np.mean(m < k) for k in range(1, 31)])
    assert abs(pm.calculate_auc(r, t, 30) - expect) < 1e-12


def test_poses_txt_roundtrip(tmp_path):
    p = random_traj(5)
    f = tmp_path / "poses.txt"
    pm.write_poses_txt(f, p)
    q = pm.read_poses_txt(f)
    for k in p:
        assert np.allclose(p[k], q[k], atol=1e-8)
