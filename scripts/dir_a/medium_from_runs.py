#!/usr/bin/env python3
"""T008：从训练日志（tensorboard）读介质参数的训练中/结束值，换算到 sparse/0 单位（σ × dataparser 尺度）。

    python scripts/dir_a/medium_from_runs.py <run_dir> [...]   # run_dir = $UWGS_OUT/T007/<ds>/<scene>/<run>
输出每个 run 的 JSON 一行：step 0 附近、3k、末步的 medium_rgb/bs/attn（三通道）。
"""
import json
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read(run: Path):
    ev = sorted(run.glob("ns/*/*/*/events.out.tfevents*"))
    tf = json.loads(next(run.glob("ns/*/*/*/dataparser_transforms.json")).read_text())
    s = tf["scale"]
    ea = EventAccumulator(str(ev[-1].parent), size_guidance={"scalars": 0})
    ea.Reload()
    out = {"run": str(run), "dataparser_scale": s}
    for key in ("medium_rgb", "medium_bs", "medium_attn"):
        vals = {}
        for c in range(3):
            tag = next((t for t in ea.Tags()["scalars"] if t.endswith(f"{key}_{c}")), None)
            if tag is None:
                continue
            sc = ea.Scalars(tag)
            for name, e in (("first", sc[0]), ("last", sc[-1])):
                v = e.value * (s if key != "medium_rgb" else 1.0)
                vals.setdefault(name, []).append(round(v, 4))
                vals.setdefault(name + "_step", e.step)
        out[key] = vals
    return out


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(json.dumps(read(Path(r)), ensure_ascii=False))
