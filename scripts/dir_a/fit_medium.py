#!/usr/bin/env python3
"""T008：用前馈深度闭式拟合后向散射（Sea-thru 的暗像素法），写 <view>/medium_init.json。

成像模型（每个通道 c）：I_c = J_c·exp(−σ_attn,c·z) + B∞,c·(1 − exp(−σ_bs,c·z))。
在很暗的像素上直接信号 J 可以忽略，I_c ≈ B∞,c·(1 − exp(−σ_bs,c·z))。做法：
  1. 训练视角的图像缩到前馈深度的分辨率；只用归一化置信度 ≥ 0.2 的像素（DA3 置信度见 prior_data.py）。
  2. 所有像素的深度在 1~99 百分位间等分 10 个区间，每个区间每个通道取最暗的 1% 像素（值与深度）。
  3. 对每个通道拟合 B∞、σ_bs：σ 在 [1e-3, 30]/z_med 上取 400 个对数间隔网格，给定 σ 时 B∞ 有闭式最小二乘解
     （截断到 [0, 1]），取残差最小者。σ 落在网格端点视为未收敛（记 converged=false）。
  4. （T010 加）可辨识性检查：若 σ·z_p1 > 2（在最近的 1% 深度处后向散射就已饱和 86% 以上），说明观测到的深度范围里
     B∞·(1 − exp(−σz)) 几乎是常数，B∞ 与 σ 无法分开（DTU-Water 上 σ 被拟到真值的 20~40 倍），也记为未收敛。
     T007/T008 用过的视图里收敛通道的 σ·z_p1 最大 1.19，不受影响。
深度单位与 sparse/0 一致（T004 同一次推理的位姿和深度），σ 单位是 1/(sparse 单位)；模型里再除以 dataparser 尺度。

    python scripts/dir_a/fit_medium.py <view_dir> [<view_dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from uwgs_ns.prior_utils import normalize_conf  # noqa: E402


def load_samples(view: Path, conf_min=0.2):
    train = (view / "train_list.txt").read_text().split()
    zs, ims = [], []
    for n in train:
        st = Path(n).stem
        d = np.load(view / "prior" / "depth" / f"{st}.npy").astype(np.float32)
        c = normalize_conf(np.load(view / "prior" / "conf" / f"{st}.npy").astype(np.float32))
        im = Image.open(view / "images" / n).convert("RGB").resize((d.shape[1], d.shape[0]), Image.BOX)
        im = np.asarray(im, dtype=np.float32) / 255.0
        m = (c >= conf_min) & np.isfinite(d) & (d > 0)
        zs.append(d[m])
        ims.append(im[m])
    return np.concatenate(zs), np.concatenate(ims), len(train)


def dark_points(z, rgb, nbins=10, frac=0.01):
    lo, hi = np.percentile(z, [1, 99])
    edges = np.linspace(lo, hi, nbins + 1)
    out = {c: ([], []) for c in range(3)}
    for i in range(nbins):
        m = (z >= edges[i]) & (z < edges[i + 1])
        if m.sum() < 100:
            continue
        zb, cb = z[m], rgb[m]
        for c in range(3):
            k = max(1, int(frac * len(zb)))
            idx = np.argpartition(cb[:, c], k)[:k]
            out[c][0].append(zb[idx])
            out[c][1].append(cb[idx, c])
    return {c: (np.concatenate(v[0]), np.concatenate(v[1])) for c, v in out.items()}


def fit_channel(z, y, zmed, n=400):
    sig = np.logspace(np.log10(1e-3), np.log10(30), n) / zmed
    best = None
    for j, s in enumerate(sig):
        f = 1 - np.exp(-s * z)
        b = float(np.clip((y * f).sum() / max((f * f).sum(), 1e-12), 0, 1))
        sse = float(((y - b * f) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, b, float(s), j)
    sse, b, s, j = best
    return {"B_inf": b, "sigma_bs": s, "rmse": (sse / len(z)) ** 0.5, "converged": 0 < j < n - 1}


def main():
    for v in sys.argv[1:]:
        view = Path(v)
        z, rgb, ntrain = load_samples(view)
        zmed = float(np.median(z))
        dp = dark_points(z, rgb)
        fits = [fit_channel(*dp[c], zmed) for c in range(3)]
        zp1 = float(np.percentile(z, 1))
        for f in fits:
            f["identifiable"] = f["sigma_bs"] * zp1 <= 2.0
            f["converged"] = bool(f["converged"] and f["identifiable"])
        res = {
            "B_inf": [f["B_inf"] for f in fits],
            "sigma_bs": [f["sigma_bs"] for f in fits],
            "rmse": [f["rmse"] for f in fits],
            "converged": [f["converged"] for f in fits],
            "identifiable": [bool(f["identifiable"]) for f in fits],
            "depth_median": zmed,
            "depth_p1_p99": [float(x) for x in np.percentile(z, [1, 99])],
            "num_train": ntrain,
            "num_dark_points": int(len(dp[0][0])),
            "note": "σ 单位为 1/(sparse/0 单位)；σ_attn 初值取 σ_bs",
        }
        (view / "medium_init.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(view, "B∞", np.round(res["B_inf"], 3), "σ_bs", np.round(res["sigma_bs"], 3),
              "σ·z_med", np.round(np.array(res["sigma_bs"]) * zmed, 2), "收敛", res["converged"])


if __name__ == "__main__":
    main()
