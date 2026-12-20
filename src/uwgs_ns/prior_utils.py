"""前馈先验的小工具（不依赖 nerfstudio，拟合脚本也用）。"""
import numpy as np


def normalize_conf(c: np.ndarray) -> np.ndarray:
    """DA3 置信度形如 1 + exp(x)（最小为 1，表示无信心）：(c − 1) / (95 百分位 − 1)，截断到 [0, 1]。"""
    p95 = float(np.percentile(c, 95))
    return np.clip((c - 1.0) / max(p95 - 1.0, 1e-6), 0.0, 1.0)
