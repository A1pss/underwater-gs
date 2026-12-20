import numpy as np

from eval import depth_metrics as dm


def make(seed=0, n=3, hw=(40, 60)):
    rng = np.random.default_rng(seed)
    gts = {f"im{i}": rng.uniform(1, 10, size=hw).astype(np.float32) for i in range(n)}
    for g in gts.values():
        g[:5] = 0  # 无效像素
    return gts


def test_identical():
    g = make()
    m, _ = dm.evaluate(g, g, align="none")
    assert m["depth_absrel"] < 1e-9 and m["depth_rmse"] < 1e-9 and m["depth_delta1"] == 1.0


def test_global_scale_recovered():
    g = make()
    p = {k: v * 0.3 for k, v in g.items()}
    m, _ = dm.evaluate(p, g, align="median")
    assert abs(m["scale"] - 1 / 0.3) < 1e-5
    assert m["depth_absrel"] < 1e-6
    m2, _ = dm.evaluate(p, g, align="none")
    assert abs(m2["depth_absrel"] - 0.7) < 1e-6


def test_per_image_scale():
    g = make()
    p = {k: v * (i + 1) for i, (k, v) in enumerate(g.items())}
    m, _ = dm.evaluate(p, g, align="median_per_image")
    assert m["depth_absrel"] < 1e-6
    m2, _ = dm.evaluate(p, g, align="median")
    assert m2["depth_absrel"] > 0.1


def test_resize_and_known_value():
    g = {"a": np.full((20, 30), 2.0, np.float32)}
    p = {"a": np.full((10, 15), 2.4, np.float32)}
    m, _ = dm.evaluate(p, g, align="none")
    assert abs(m["depth_absrel"] - 0.2) < 1e-6
    assert abs(m["depth_rmse"] - 0.4) < 1e-6
    assert m["depth_delta1"] == 1.0
    p2 = {"a": np.full((10, 15), 2.5, np.float32)}
    m3, _ = dm.evaluate(p2, g, align="none")
    assert m3["depth_delta1"] == 0.0  # 比值恰为 1.25 不计入（严格小于）
