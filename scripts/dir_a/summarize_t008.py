#!/usr/bin/env python3
"""T008 汇总：消融 A0~A6（DA3 初始化 + 位姿联合优化为基础），三种子均值 ± 样本标准差（ddof=1）。

运行目录在 $UWGS_OUT/T007/<dataset>/<scene>/<run>[_seedN]/（与 T007 同一棵树）：
  A0 = uwgsa_da3（T007）；A1 = a2m；A2 = a2u；A3 = a2c；A4 = a2t；A5 = a2ct；A6 = a2mct（λ 用默认值）。
读：{direct,ttpo}/metrics.json（统一评测脚本）、ttpo/depth_metrics.json（FLSea，eval_depth_t008.py）、
    训练日志里每 1000 步的全部测试图 PSNR（直接渲染，看收敛速度）、medium 参数（换算到 sparse/0 单位）。
写：results/T008/runs.csv、results/T008/ablation.csv、results/T008/medium_fit_vs_learned.csv

    python scripts/dir_a/summarize_t008.py
"""
import csv
import json
import os
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs")) / "T007"
RES = REPO / "results" / "T008"
GROUPS = {"uwgsa": "A0", "a2m": "A1", "a2u": "A2", "a2c": "A3", "a2t": "A4", "a2ct": "A5", "a2mct": "A6",
          "a2ctL0p3": "A5_lam0.3", "a2mctL0p3": "A6_lam0.3"}  # λ 敏感性（1 个种子）
SCENES = {
    "seathru_nerf": ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"],
    "sotrue": ["turbid0_trial1", "turbid1_trial1", "turbid2_trial1"],
    "flsea_vi": ["coral_table_loop", "sub_pier", "tiny_canyon", "u_canyon"],
}
CONV_STEPS = (3000, 7000, 14000)


def tb_scalars(run: Path):
    """读训练日志（很慢，约 58 MB/个），结果缓存在 <run>/tb_summary.json。"""
    cache = run / "tb_summary.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = _tb_scalars(run)
    if out and (run / "ttpo" / "metrics.json").exists():  # 训练已结束才缓存
        cache.write_text(json.dumps(out))
    return out


def _tb_scalars(run: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return {}
    ev = sorted(run.glob("ns/*/*/*/events.out.tfevents*"))
    if not ev:
        return {}
    ea = EventAccumulator(str(ev[-1].parent), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    tags = ea.Tags()["scalars"]
    t = "Eval Images Metrics Dict (all images)/psnr"
    if t in tags:
        d = {e.step: e.value for e in ea.Scalars(t)}
        for s in CONV_STEPS:
            if s in d:
                out[f"conv_psnr_{s // 1000}k"] = d[s]
    tf = next(run.glob("ns/*/*/*/dataparser_transforms.json"), None)
    if tf is not None:
        scale = json.loads(tf.read_text())["scale"]
        for key in ("medium_rgb", "medium_bs", "medium_attn"):
            for c in range(3):
                tag = next((x for x in tags if x.endswith(f"{key}_{c}")), None)
                if tag:
                    sc = ea.Scalars(tag)
                    k = 1.0 if key == "medium_rgb" else scale
                    out[f"{key}{c}_first"] = sc[0].value * k
                    out[f"{key}{c}_last"] = sc[-1].value * k
    return out


def _prefetch(runs):
    from multiprocessing import Pool
    todo = [r for r in runs if not (r / "tb_summary.json").exists() and (r / "ttpo" / "metrics.json").exists()]
    if todo:
        with Pool(min(16, len(todo))) as p:
            p.map(tb_scalars, todo)


def collect():
    rows = []
    runs = []
    for ds, scenes in SCENES.items():
        for sc in scenes:
            d = OUT / ds / sc
            if d.exists():
                runs += [rd for rd in d.iterdir()
                         if (m := re.match(r"^([A-Za-z0-9]+)_da3(?:_seed(\d+))?$", rd.name)) and m.group(1) in GROUPS]
    _prefetch(runs)
    for ds, scenes in SCENES.items():
        for sc in scenes:
            d = OUT / ds / sc
            if not d.exists():
                continue
            for rd in sorted(d.iterdir()):
                m = re.match(r"^([A-Za-z0-9]+)_da3(?:_seed(\d+))?$", rd.name)
                if not m or m.group(1) not in GROUPS:
                    continue
                r = {"dataset": ds, "scene": sc, "group": GROUPS[m.group(1)], "run": rd.name, "seed": int(m.group(2) or 0)}
                for sub in ("direct", "ttpo"):
                    f = rd / sub / "metrics.json"
                    if f.exists():
                        for k, v in json.loads(f.read_text())["metrics"].items():
                            r[f"{sub}_{k}"] = v
                f = rd / "ttpo" / "depth_metrics.json"
                if f.exists():
                    dm = json.loads(f.read_text())
                    r.update({"depth_absrel": dm["depth_absrel"], "depth_delta1": dm["depth_delta1"], "depth_rmse": dm["depth_rmse"]})
                f = rd / "efficiency.json"
                if f.exists():
                    r["train_min"] = json.loads(f.read_text()).get("train_min")
                r.update(tb_scalars(rd))
                if "ttpo_psnr" in r:
                    rows.append(r)
    return rows


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    rows = collect()
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(RES / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["scene"], r["group"])].append(r)
    keys = ["ttpo_psnr", "ttpo_ssim", "ttpo_lpips_vgg", "direct_psnr", "depth_absrel", "depth_delta1", "depth_rmse",
            "conv_psnr_3k", "conv_psnr_7k", "conv_psnr_14k", "train_min"]
    out = []
    for (ds, sc, g), rs in sorted(groups.items()):
        o = {"dataset": ds, "scene": sc, "group": g, "n_seeds": len(rs)}
        for k in keys:
            m, s = mean_std([r.get(k) for r in rs])
            if m is not None:
                o[k], o[k + "_std"] = round(m, 5), round(s, 5)
        out.append(o)
    cols = ["dataset", "scene", "group", "n_seeds"] + [x for k in keys for x in (k, k + "_std")]
    with open(RES / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    # 拟合值 vs 训练收敛值（A0，三种子平均；单位 sparse/0）
    med = []
    for ds, scenes in SCENES.items():
        for sc in scenes:
            mi = OUT / "data" / ds / sc / "da3" / "medium_init.json"
            if not mi.exists():
                continue
            fit = json.loads(mi.read_text())
            a0 = groups.get((ds, sc, "A0"), [])
            a6 = groups.get((ds, sc, "A6"), [])
            for c in range(3):
                o = {"dataset": ds, "scene": sc, "channel": "RGB"[c],
                     "fit_B_inf": fit["B_inf"][c], "fit_sigma_bs": fit["sigma_bs"][c], "fit_converged": fit["converged"][c]}
                for name, rs in (("A0", a0), ("A6", a6)):
                    for key in ("medium_rgb", "medium_bs", "medium_attn"):
                        m, _ = mean_std([r.get(f"{key}{c}_last") for r in rs])
                        o[f"{name}_{key}_last"] = None if m is None else round(m, 4)
                    m, _ = mean_std([r.get(f"medium_rgb{c}_first") for r in rs])
                    o[f"{name}_medium_rgb_first"] = None if m is None else round(m, 4)
                    m, _ = mean_std([r.get(f"medium_bs{c}_first") for r in rs])
                    o[f"{name}_medium_bs_first"] = None if m is None else round(m, 4)
                med.append(o)
    if med:
        with open(RES / "medium_fit_vs_learned.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(med[0]))
            w.writeheader()
            w.writerows(med)
    print(f"runs {len(rows)}；ablation {len(out)} 行 -> {RES}")


if __name__ == "__main__":
    main()
