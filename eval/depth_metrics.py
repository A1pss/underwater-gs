"""深度指标（docs/metrics.md 第 3.1 节）：AbsRel、δ<1.25、RMSE。

- 只在参考深度有效（>0 且有限）的像素上计算，可另给 [min_depth, max_depth] 截断；
- 预测深度分辨率与参考不同时，双线性插值到参考分辨率；
- 对齐模式：
    none    不对齐（方法有绝对尺度时）；
    median  每个场景一个全局尺度因子 s = median(d*/d)（所有图、所有有效像素合并求中值），文档规定的主口径；
    median_per_image  每张图单独求中值比（只作补充，单目深度论文常用）。
- 每张图算一个值，再对图取平均。

用法：
    python -m eval.depth_metrics --pred <depth 目录> --gt <depth_gt 目录> [--align median] [--names ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def resize_depth(d: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if d.shape == tuple(hw):
        return d
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(d, dtype=np.float32))[None, None]
    return F.interpolate(t, size=hw, mode="bilinear", align_corners=False)[0, 0].numpy()


def valid_mask(gt, pred=None, min_depth=None, max_depth=None):
    m = np.isfinite(gt) & (gt > 0)
    if min_depth is not None:
        m &= gt >= min_depth
    if max_depth is not None:
        m &= gt <= max_depth
    if pred is not None:
        m &= np.isfinite(pred) & (pred > 0)
    return m


def image_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred、gt 为已筛选的一维有效像素。"""
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "depth_absrel": float(np.mean(np.abs(pred - gt) / gt)),
        "depth_delta1": float(np.mean(ratio < 1.25)),
        "depth_rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
    }


def evaluate(preds: dict[str, np.ndarray], gts: dict[str, np.ndarray], align="median",
             min_depth=None, max_depth=None) -> dict:
    """preds、gts：名字 -> 深度图。只评估两边都有的名字。"""
    names = sorted(set(preds) & set(gts))
    if not names:
        raise ValueError("预测与参考没有同名深度图")
    pairs = []
    for n in names:
        g = gts[n].astype(np.float64)
        p = resize_depth(preds[n], g.shape).astype(np.float64)
        m = valid_mask(g, p, min_depth, max_depth)
        if m.sum() < 10:
            continue
        pairs.append((n, p[m], g[m]))
    if align == "median":
        s = float(np.median(np.concatenate([g / p for _, p, g in pairs])))
    else:
        s = 1.0
    per_image = {}
    for n, p, g in pairs:
        si = float(np.median(g / p)) if align == "median_per_image" else s
        per_image[n] = image_metrics(p * si, g)
    keys = ["depth_absrel", "depth_delta1", "depth_rmse"]
    out = {k: float(np.mean([v[k] for v in per_image.values()])) for k in keys}
    out["num_images"] = len(per_image)
    out["align"] = align
    if align == "median":
        out["scale"] = s
    return out, per_image


def load_dir(d: Path, names=None) -> dict[str, np.ndarray]:
    d = Path(d)
    stems = None if names is None else {Path(n).stem for n in names}
    out = {}
    for f in sorted(d.glob("*.npy")):
        if stems is None or f.stem in stems:
            out[f.stem] = np.load(f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="深度指标")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--align", default="median", choices=["none", "median", "median_per_image"])
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--min-depth", type=float)
    ap.add_argument("--max-depth", type=float)
    a = ap.parse_args(argv)
    mean, _ = evaluate(load_dir(a.pred, a.names), load_dir(a.gt, a.names), a.align, a.min_depth, a.max_depth)
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
