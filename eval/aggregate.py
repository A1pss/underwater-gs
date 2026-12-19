"""把 $UWGS_OUT/<task>/ 下所有 metrics.json 汇总成 results/<task>/<dataset>.csv。

每行一个“场景 × 方法（× 种子）”，列名与 docs/metrics.md 的字段名一致；没算的指标留空。

    python -m eval.aggregate --task T003
    python -m eval.aggregate --task T003 --root /path/to/outputs --results results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

ID_COLS = ["task", "dataset", "scene", "method", "seed"]
# 列顺序按 docs/metrics.md：渲染、位姿、深度、网格、效率
METRIC_COLS = [
    "psnr", "ssim", "lpips_vgg", "lpips_alex",
    "reg_rate", "ate_rmse", "rre_deg", "rte_deg", "auc5", "auc15", "auc30",
    "depth_absrel", "depth_delta1", "depth_rmse",
    "chamfer", "chamfer_acc", "chamfer_comp", "fscore", "normal_err_deg",
]
EFF_COLS = ["train_min", "init_min", "fps", "peak_mem_gb", "num_gaussians"]
TAIL_COLS = ["num_test_views", "eval_resolution", "notes"]


def collect(task_root: Path) -> list[dict]:
    rows = []
    for p in sorted(task_root.rglob("metrics.json")):
        d = json.loads(p.read_text())
        row = {k: d.get(k) for k in ID_COLS}
        row.update(d.get("metrics", {}))
        row.update(d.get("efficiency", {}))
        info = d.get("eval_info", {}).get("render", {})
        if info:
            row["num_test_views"] = info.get("num_test_views")
            row["eval_resolution"] = "x".join(str(x) for x in info.get("eval_resolution", []))
        row["notes"] = d.get("notes")
        row["_path"] = str(p)
        rows.append(row)
    return rows


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def write_csvs(rows: list[dict], out_dir: Path) -> list[Path]:
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    written = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds, rs in sorted(by_ds.items()):
        extra = sorted({k for r in rs for k in r} - set(ID_COLS + METRIC_COLS + EFF_COLS + TAIL_COLS) - {"_path"})
        present = [c for c in METRIC_COLS + EFF_COLS if any(r.get(c) is not None for r in rs)]
        cols = ID_COLS + present + extra + TAIL_COLS
        rs = sorted(rs, key=lambda r: (str(r["scene"]), str(r["method"]), r.get("seed") or 0))
        p = out_dir / f"{ds}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in rs:
                w.writerow([_fmt(r.get(c)) for c in cols])
        written.append(p)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="汇总 metrics.json 为 CSV")
    ap.add_argument("--task", required=True)
    ap.add_argument("--root", default=os.environ.get("UWGS_OUT"), help="默认 $UWGS_OUT")
    ap.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--exclude", default="", help="逗号分隔，方法名在其中的行不汇总（如自检用的 3dgs_check）")
    a = ap.parse_args(argv)
    if not a.root:
        raise SystemExit("未设置 $UWGS_OUT，请用 --root 指定")
    rows = collect(Path(a.root) / a.task)
    excl = {x for x in a.exclude.split(",") if x}
    rows = [r for r in rows if r["method"] not in excl]
    if not rows:
        raise SystemExit(f"{Path(a.root) / a.task} 下没有 metrics.json")
    for p in write_csvs(rows, Path(a.results) / a.task):
        print(f"-> {p}")


if __name__ == "__main__":
    main()
