"""效率指标的最小单元测试。"""

import json
import time

import pytest
import torch

from eval import efficiency as eff


def test_track_training_time_and_mem():
    with eff.track_training() as res:
        time.sleep(0.12)
        if torch.cuda.is_available():
            x = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")  # 0.25 GB
            del x
    assert res["train_min"] * 60 == pytest.approx(0.12, abs=0.05)
    if torch.cuda.is_available():
        assert res["peak_mem_gb"] >= 0.25 - 1e-6


def test_timed_decorator():
    @eff.timed
    def f(a):
        return a + 1
    out, e = f(1)
    assert out == 2 and "train_min" in e


def test_measure_fps_counts_frames():
    calls = []
    fps = eff.measure_fps(lambda v: (calls.append(v), time.sleep(0.01)), list(range(5)), warmup=10, repeats=2)
    assert len(calls) == 10 + 10           # 预热 10 帧 + 5 视角 × 2 遍
    assert 50 < fps < 110                  # 每帧约 10 ms


def test_count_gaussians_ply(tmp_path):
    p = tmp_path / "point_cloud.ply"
    p.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1234\nproperty float x\nend_header\n" + b"\0" * 16)
    assert eff.count_gaussians(p) == 1234


def test_count_gaussians_ckpt(tmp_path):
    p = tmp_path / "step-000029999.ckpt"
    torch.save({"pipeline": {"_model.gauss_params.means": torch.zeros(77, 3)}}, p)
    assert eff.count_gaussians(p) == 77


def test_save_efficiency_merges(tmp_path):
    eff.save_efficiency(tmp_path, train_min=1.5)
    eff.save_efficiency(tmp_path, fps=100.0, peak_mem_gb=None)
    d = json.loads((tmp_path / "efficiency.json").read_text())
    assert d == {"train_min": 1.5, "fps": 100.0}
