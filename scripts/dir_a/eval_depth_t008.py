#!/usr/bin/env python3
"""T008：FLSea 上渲染深度 vs 米制深度真值（eval/depth_metrics.py，每个场景一个全局中值尺度）。

对每个 run 目录评：
  ttpo/depth/*.npy         测试视角（位姿对齐后渲染）→ ttpo/depth_metrics.json
  direct/depth/*.npy       测试视角（直接渲染）       → direct/depth_metrics.json
  train_views/depth/*.npy  训练视角（若有，选超参用） → train_views/depth_metrics.json
另把前馈先验（<view>/prior/depth）在同样视角上的误差写到 <view>/prior_depth_metrics.json 作参照。

    python scripts/dir_a/eval_depth_t008.py <run_dir> [...]    # run_dir = $UWGS_OUT/T007/flsea_vi/<scene>/<run>
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.depth_metrics import evaluate, load_dir  # noqa: E402

DATA = REPO / "data" / "processed" / "flsea_vi"
VIEWS = REPO / "outputs" / "T007" / "data" / "flsea_vi"


def run_one(run: Path):
    scene = run.parent.name
    gts = load_dir(DATA / scene / "depth_gt")
    res = {}
    for sub in ("ttpo", "direct", "train_views"):
        d = run / sub / "depth"
        if not d.exists():
            continue
        m, _ = evaluate(load_dir(d), gts, align="median")
        (run / sub / "depth_metrics.json").write_text(json.dumps(m, indent=1))
        res[sub] = m
    return res


def prior(scene: str):
    view = VIEWS / scene / "da3"
    gts = load_dir(DATA / scene / "depth_gt")
    pri = load_dir(view / "prior" / "depth")
    out = {}
    for split in ("train", "test"):
        names = (view / f"{split}_list.txt").read_text().split()
        stems = {Path(n).stem for n in names}
        m, _ = evaluate({k: v for k, v in pri.items() if k in stems}, gts, align="median")
        out[split] = m
    (view / "prior_depth_metrics.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    scenes = set()
    for r in sys.argv[1:]:
        r = Path(r)
        scenes.add(r.parent.name)
        res = run_one(r)
        print(r.name, {k: (round(v["depth_absrel"], 4), round(v["depth_delta1"], 4)) for k, v in res.items()})
    for sc in sorted(scenes):
        p = prior(sc)
        print("prior", sc, {k: (round(v["depth_absrel"], 4), round(v["depth_delta1"], 4)) for k, v in p.items()})
