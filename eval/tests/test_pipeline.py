"""run_eval 与 aggregate 的端到端测试（假数据）。"""

import csv
import json

import numpy as np
from PIL import Image

from eval import aggregate, run_eval


def _make_scene(tmp_path):
    gt = tmp_path / "processed" / "toy" / "s1"
    (gt / "images").mkdir(parents=True)
    names = [f"img{i:02d}.png" for i in range(16)]
    rng = np.random.default_rng(0)
    for n in names:
        Image.fromarray((rng.random((64, 96, 3)) * 255).astype(np.uint8)).save(gt / "images" / n)
    test = [n for i, n in enumerate(sorted(names)) if i % 8 == 0]
    (gt / "split.json").write_text(json.dumps({"train": [n for n in names if n not in test], "test": test}))
    return gt, test


def test_run_eval_and_aggregate(tmp_path):
    gt, test = _make_scene(tmp_path)
    out_root = tmp_path / "out"
    for method, noise in (("perfect", 0.0), ("noisy", 0.1)):
        pred = out_root / "TXXX" / "toy" / "s1" / method
        (pred / "renders").mkdir(parents=True)
        for n in test:
            a = np.asarray(Image.open(gt / "images" / n), dtype=np.float32) / 255
            a = np.clip(a + noise * np.random.default_rng(1).standard_normal(a.shape), 0, 1)
            Image.fromarray((a * 255).round().astype(np.uint8)).save(pred / "renders" / n)
        (pred / "efficiency.json").write_text(json.dumps({"train_min": 2.0, "peak_mem_gb": 1.0}))
        res = run_eval.main(["--task", "TXXX", "--dataset", "toy", "--scene", "s1", "--method", method,
                             "--pred", str(pred), "--gt", str(gt), "--fps", "120", "--device", "cpu"])
        assert set(res["metrics"]) == {"psnr", "ssim", "lpips_vgg", "lpips_alex"}
        assert res["efficiency"] == {"train_min": 2.0, "peak_mem_gb": 1.0, "fps": 120.0}
        assert res["eval_info"]["render"]["num_test_views"] == 2
        assert "num_gaussians" not in res["efficiency"]   # 没算的字段省略，不写 0
        m = json.loads((pred / "metrics.json").read_text())
        assert m["task"] == "TXXX" and m["seed"] == 0
    aggregate.main(["--task", "TXXX", "--root", str(out_root), "--results", str(tmp_path / "results")])
    rows = list(csv.DictReader(open(tmp_path / "results" / "TXXX" / "toy.csv")))
    assert [r["method"] for r in rows] == ["noisy", "perfect"]
    assert float(rows[1]["psnr"]) == 100.0 and float(rows[0]["psnr"]) < 30
    assert "num_gaussians" not in rows[0]
