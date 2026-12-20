#!/usr/bin/env python3
"""T004 补充实验：浑浊图像的简单增强（逐通道 0.5–99.5 百分位拉伸 + LAB 亮度 CLAHE），
生成一个只含 images/ 的场景目录，供 infer.py 使用。只用来判断“前馈模型在浑水中失效是否只是对比度问题”。

    python scripts/feedforward/enhance.py --scene <processed 场景> --out <新场景目录> [--stride 2]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--clip", type=float, default=3.0)
a = ap.parse_args()
src = sorted((Path(a.scene) / "images").iterdir())[:: a.stride]
dst = Path(a.out) / "images"
dst.mkdir(parents=True, exist_ok=True)
clahe = cv2.createCLAHE(clipLimit=a.clip, tileGridSize=(8, 8))
for p in src:
    img = cv2.imread(str(p)).astype(np.float32)
    for c in range(3):
        lo, hi = np.percentile(img[..., c], [0.5, 99.5])
        img[..., c] = np.clip((img[..., c] - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    cv2.imwrite(str(dst / p.name), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
print(len(src), "->", dst)
