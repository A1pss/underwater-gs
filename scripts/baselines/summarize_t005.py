"""T005 汇总：DTU 网格精度（官方 DTUeval 脚本 + 统一 eval/mesh_metrics.py）与 SeaThru-NeRF 渲染指标。

用法：python scripts/baselines/summarize_t005.py
输出：results/T005/dtu.csv、results/T005/seathru_nerf.csv
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("UWGS_OUT", ROOT / "outputs")) / "T005"
RES = ROOT / "results" / "T005"

# 论文报告值（Chamfer，mm）。2DGS：论文表 1；PGSR：仓库 README 的 Code_V1.0 一行（论文表值在括号里写进 notes）。
PAPER = {
    "2dgs": {24: 0.48, 37: 0.91, 105: 0.76},
    "pgsr": {24: 0.33, 37: 0.51, 105: 0.48},
}
PGSR_PAPER_TABLE = {24: 0.34, 37: 0.58, 105: 0.51}
SCANS = [24, 37, 105]
SCENES = ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]


def count_gaussians(run: Path) -> int | None:
    pcs = sorted((run / "point_cloud").glob("iteration_*/point_cloud.ply"),
                 key=lambda p: int(p.parent.name.split("_")[1]))
    if not pcs:
        return None
    with open(pcs[-1], "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])
            if line.startswith(b"end_header"):
                break
    return None


def read_json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def dtu_rows() -> list[dict]:
    rows = []
    for m in ["2dgs", "pgsr"]:
        for s in SCANS:
            run = OUT / "dtu" / m / f"scan{s}"
            off = read_json(run / "eval_official" / "results.json")
            ours = read_json(run / "mesh_metrics.json")
            eff = read_json(run / "efficiency.json")
            if not off and not ours:
                continue
            o, u = off.get("overall"), ours.get("chamfer")
            rel = abs(u - o) / o * 100 if (o and u) else None
            notes = f"论文表值 {PGSR_PAPER_TABLE[s]}" if m == "pgsr" else ""
            rows.append({
                "method": m, "scan": s,
                "official_acc": off.get("mean_d2s"), "official_comp": off.get("mean_s2d"), "official_chamfer": o,
                "ours_acc": ours.get("chamfer_acc"), "ours_comp": ours.get("chamfer_comp"), "ours_chamfer": u,
                "ours_vs_official_pct": rel, "paper_chamfer": PAPER[m][s],
                "train_min": eff.get("train_min"), "peak_mem_gb": eff.get("peak_mem_gb"),
                "num_gaussians": count_gaussians(run), "notes": notes,
            })
    return rows


def seathru_rows() -> list[dict]:
    rows = []
    for sc in SCENES:
        for m in ["2dgs", "pgsr"]:
            run = OUT / "seathru_nerf" / sc / m
            r = read_json(run / "metrics.json")
            if not r:
                continue
            met, eff = r.get("metrics", {}), r.get("efficiency", {})
            rows.append({
                "task": "T005", "dataset": "seathru_nerf", "scene": sc, "method": m, "seed": 0,
                "psnr": met.get("psnr"), "ssim": met.get("ssim"),
                "lpips_vgg": met.get("lpips_vgg"), "lpips_alex": met.get("lpips_alex"),
                "train_min": eff.get("train_min"), "peak_mem_gb": eff.get("peak_mem_gb"),
                "num_gaussians": count_gaussians(run),
                "num_test_views": r.get("eval_info", {}).get("render", {}).get("num_test_views"),
                "notes": "无介质建模，作者默认超参，30k 步",
            })
    return rows


def write(rows: list[dict], path: Path) -> None:
    if not rows:
        print(f"跳过 {path}（无结果）")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"-> {path}（{len(rows)} 行）")


if __name__ == "__main__":
    write(dtu_rows(), RES / "dtu.csv")
    write(seathru_rows(), RES / "seathru_nerf.csv")
