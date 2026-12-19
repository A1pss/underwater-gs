"""渲染指标的最小单元测试。"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eval import render_metrics as rm

ROOT = Path(__file__).resolve().parents[2]
GS_DIR = ROOT / "external" / "gaussian-splatting"


def rand_img(h=64, w=80, seed=0):
    return np.random.default_rng(seed).random((h, w, 3), dtype=np.float32)


def T(x):
    return rm.to_tensor(x)


def test_psnr_identical_capped():
    x = T(rand_img())
    assert rm.psnr(x, x) == rm.PSNR_MAX_DB


def test_psnr_known_value():
    # 常数偏移 0.1 -> MSE = 0.01 -> PSNR = 20 dB
    x = np.full((32, 32, 3), 0.5, np.float32)
    assert rm.psnr(T(x + 0.1), T(x)) == pytest.approx(20.0, abs=1e-5)


def test_psnr_rgb_joint_mse():
    # 只有一个通道有误差：MSE 按三通道一起平均 -> 0.01 / 3
    x = np.full((16, 16, 3), 0.5, np.float32)
    y = x.copy()
    y[..., 0] += 0.1
    assert rm.psnr(T(y), T(x)) == pytest.approx(10 * math.log10(3 / 0.01), abs=1e-4)


def test_ssim_identical_is_one():
    x = T(rand_img())
    assert rm.ssim(x, x) == pytest.approx(1.0, abs=1e-6)


def test_ssim_decreases_with_noise():
    x = rand_img()
    n1 = np.clip(x + 0.05 * np.random.default_rng(1).standard_normal(x.shape), 0, 1).astype(np.float32)
    n2 = np.clip(x + 0.20 * np.random.default_rng(2).standard_normal(x.shape), 0, 1).astype(np.float32)
    assert 1.0 > rm.ssim(T(n1), T(x)) > rm.ssim(T(n2), T(x))


@pytest.mark.skipif(not (GS_DIR / "utils" / "loss_utils.py").exists(), reason="未克隆 3DGS 官方代码")
def test_ssim_matches_3dgs_official():
    sys.path.insert(0, str(GS_DIR))
    try:
        from utils.loss_utils import ssim as gs_ssim
    finally:
        sys.path.remove(str(GS_DIR))
    x = rand_img(96, 128, 3)
    y = np.clip(x + 0.1 * np.random.default_rng(4).standard_normal(x.shape), 0, 1).astype(np.float32)
    ours = rm.ssim(T(y), T(x))
    ref = gs_ssim(T(y), T(x)).item()
    assert ours == pytest.approx(ref, abs=1e-6)


def test_lpips_identical_zero_and_positive():
    lp = rm.LPIPSMetric(("vgg", "alex"), "cuda" if torch.cuda.is_available() else "cpu")
    x = T(rand_img(64, 64))
    y = T(np.clip(rand_img(64, 64) * 0.5 + 0.25, 0, 1))
    same = lp(x, x)
    diff = lp(y, x)
    for k in ("lpips_vgg", "lpips_alex"):
        assert same[k] == pytest.approx(0.0, abs=1e-6)
        assert diff[k] > 0.05


def test_load_image_alpha_composite(tmp_path):
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., 0] = 255      # 纯红
    rgba[..., 3] = 0        # 全透明
    rgba[0, 0, 3] = 255     # 左上角不透明
    p = tmp_path / "a.png"
    Image.fromarray(rgba, "RGBA").save(p)
    img = rm.load_image(p, bg=(1.0, 1.0, 1.0))
    assert img.dtype == np.float32 and img.shape == (4, 4, 3)
    np.testing.assert_allclose(img[0, 0], [1, 0, 0])
    np.testing.assert_allclose(img[1, 1], [1, 1, 1])


def _save(p, arr):
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(p)


def test_pair_by_name_and_missing(tmp_path):
    r, g = tmp_path / "r", tmp_path / "g"
    r.mkdir(); g.mkdir()
    for n in ("a", "b", "c"):
        _save(g / f"{n}.JPG", rand_img(8, 8))
    _save(r / "a.png", rand_img(8, 8))
    _save(r / "c.png", rand_img(8, 8))
    pairs = rm.pair_images(r, g, names=["a.JPG", "c.JPG"])
    assert [p[0] for p in pairs] == ["a", "c"]
    with pytest.raises(FileNotFoundError):
        rm.pair_images(r, g, names=["a.JPG", "b.JPG"])


def test_pair_by_order(tmp_path):
    r, g = tmp_path / "r", tmp_path / "g"
    r.mkdir(); g.mkdir()
    for i, n in enumerate(("x1", "x2", "x3", "x4")):
        _save(g / f"{n}.png", rand_img(8, 8, i))
    for i in range(2):
        _save(r / f"{i:05d}.png", rand_img(8, 8, i))
    pairs = rm.pair_images(r, g, names=["x1.png", "x3.png"], by_order=True)
    assert [(p[0], p[1].name) for p in pairs] == [("x1", "00000.png"), ("x3", "00001.png")]


def test_size_mismatch_requires_resize(tmp_path):
    r, g = tmp_path / "r", tmp_path / "g"
    r.mkdir(); g.mkdir()
    big = rand_img(32, 48)
    _save(g / "a.png", big)
    Image.open(g / "a.png").resize((24, 16), Image.BICUBIC).save(r / "a.png")
    pairs = rm.pair_images(r, g)
    with pytest.raises(ValueError):
        rm.evaluate_pairs(pairs, "cpu", lpips_nets=(), progress=False)
    mean, _ = rm.evaluate_pairs(pairs, "cpu", lpips_nets=(), resize_gt="bicubic", progress=False)
    # 渲染图就是用同样方式缩放的真值图，所以应完全一致
    assert mean["psnr"] == rm.PSNR_MAX_DB and mean["ssim"] == pytest.approx(1.0, abs=1e-6)
