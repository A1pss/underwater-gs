"""渲染指标：PSNR、SSIM、LPIPS（VGG 与 AlexNet）。

定义见 docs/metrics.md 第 1 节：
- 图像统一转为 float32、值域 [0, 1]，RGB 三通道；
- PSNR：每张图对 RGB 三通道一起算 MSE，再对测试集取平均；
- SSIM：11×11 高斯窗、σ=1.5、零填充、C1=0.01²、C2=0.03²，与 3DGS 官方 utils/loss_utils.ssim 逐行一致；
- LPIPS：官方 lpips 包（v0.1），输入从 [0, 1] 线性映射到 [-1, 1]（normalize=True）。

命令行用法：
    python -m eval.render_metrics --renders <渲染图目录> --gt <真值图目录> [--out per_view.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMG_EXTS = (".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG", ".tif", ".tiff", ".exr")

# PSNR 上限：两图完全相同时 MSE=0，PSNR 为无穷；统一截断到 100 dB，避免平均值变成 inf
PSNR_MAX_DB = 100.0


# ---------------------------------------------------------------- 读图


def load_image(path: str | Path, bg: tuple[float, float, float] = (0.0, 0.0, 0.0),
               size: tuple[int, int] | None = None, resample: str = "bicubic") -> np.ndarray:
    """读一张图，返回 float32、[0, 1]、H×W×3。

    带 alpha 通道的图按 rgb * a + bg * (1 - a) 合成背景（bg 为 [0, 1] 的 RGB）。
    size=(W, H) 时先用 PIL 缩放（在 8 位图上缩放，与 3DGS 的 -r 下采样一致）。
    """
    im = Image.open(path)
    if size is not None and im.size != tuple(size):
        im = im.resize(tuple(size), resample=_PIL_RESAMPLE[resample])
    if im.mode in ("I;16", "I;16B", "I"):
        arr = np.asarray(im, dtype=np.float32) / 65535.0
        arr = np.repeat(arr[..., None], 3, axis=2)
        return arr
    if im.mode in ("L", "P", "LA", "RGB", "RGBA", "PA"):
        im = im.convert("RGBA") if ("A" in im.mode or "transparency" in im.info) else im.convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if arr.shape[2] == 4:
        rgb, a = arr[..., :3], arr[..., 3:4]
        arr = rgb * a + np.asarray(bg, dtype=np.float32)[None, None, :] * (1.0 - a)
    return np.clip(arr[..., :3], 0.0, 1.0).astype(np.float32)


_PIL_RESAMPLE = {
    "nearest": Image.NEAREST,
    "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC,
    "lanczos": Image.LANCZOS,
    "area": Image.BOX,
}


def to_tensor(img: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """H×W×3 numpy -> 1×3×H×W float32 tensor。"""
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(device)


def list_images(d: str | Path) -> dict[str, Path]:
    """目录下的图像，键为不带扩展名的文件名。"""
    out = {}
    for p in sorted(Path(d).iterdir()):
        if p.is_file() and p.suffix in IMG_EXTS:
            if p.stem in out:
                raise ValueError(f"{d} 中有同名不同扩展名的文件：{p.stem}")
            out[p.stem] = p
    return out


def pair_images(renders_dir: str | Path, gt_dir: str | Path, names: list[str] | None = None,
                by_order: bool = False) -> list[tuple[str, Path, Path]]:
    """按文件名（忽略扩展名）配对渲染图与真值图。

    names 给定时只评这些图（文件名，可带扩展名），缺图直接报错，不静默跳过。
    by_order=True 时把两个目录各自按文件名排序后逐个配对（用于 3DGS 那种 00000.png 命名的输出），
    此时两边数量必须相同。
    """
    rend = list_images(renders_dir)
    gt = list_images(gt_dir)
    if by_order:
        if names is not None:
            gt = {Path(n).stem: gt[Path(n).stem] for n in sorted(names)}
        if len(rend) != len(gt):
            raise ValueError(f"按顺序配对要求数量一致：渲染 {len(rend)} 张，真值 {len(gt)} 张")
        return [(g, rend[r], gt[g]) for r, g in zip(sorted(rend), sorted(gt))]
    stems = [Path(n).stem for n in names] if names is not None else sorted(gt)
    missing = [s for s in stems if s not in rend]
    if missing:
        raise FileNotFoundError(f"渲染目录缺少 {len(missing)} 张图：{missing[:5]}")
    missing_gt = [s for s in stems if s not in gt]
    if missing_gt:
        raise FileNotFoundError(f"真值目录缺少 {len(missing_gt)} 张图：{missing_gt[:5]}")
    return [(s, rend[s], gt[s]) for s in sorted(stems)]


# ---------------------------------------------------------------- 指标


def psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """单张图 PSNR（dB），RGB 三通道一起算 MSE；完全相同时返回 PSNR_MAX_DB。"""
    mse = torch.mean((pred.double() - gt.double()) ** 2).item()
    if mse <= 10.0 ** (-PSNR_MAX_DB / 10.0):
        return PSNR_MAX_DB
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    x = torch.arange(window_size, dtype=torch.float64) - window_size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    return g[:, None] @ g[None, :]


def ssim(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> float:
    """单张图 SSIM，实现与 3DGS 官方 utils/loss_utils.ssim 一致（逐通道高斯卷积、零填充、全图取平均）。"""
    c = pred.shape[1]
    w = _gaussian_window(window_size, sigma).to(pred.device, pred.dtype)
    w = w.expand(c, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    def conv(x):
        return F.conv2d(x, w, padding=pad, groups=c)

    mu1, mu2 = conv(pred), conv(gt)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = conv(pred * pred) - mu1_sq
    s2 = conv(gt * gt) - mu2_sq
    s12 = conv(pred * gt) - mu12
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return m.mean().item()


class LPIPSMetric:
    """官方 lpips 包的封装，网络只建一次。"""

    def __init__(self, nets=("vgg", "alex"), device: str | torch.device = "cuda"):
        import lpips  # 延迟导入，只算 PSNR/SSIM 时不需要

        self.device = device
        self.models = {}
        for n in nets:
            m = lpips.LPIPS(net=n, version="0.1", verbose=False).to(device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models[n] = m

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
        pred, gt = pred.to(self.device), gt.to(self.device)
        return {f"lpips_{n}": m(pred, gt, normalize=True).item() for n, m in self.models.items()}


# ---------------------------------------------------------------- 批量计算


@torch.no_grad()
def evaluate_pairs(pairs: list[tuple[str, Path, Path]], device: str | None = None,
                   bg=(0.0, 0.0, 0.0), lpips_nets=("vgg", "alex"), resize_gt: str = "none",
                   progress: bool = True) -> tuple[dict, dict]:
    """对配好的图逐张计算指标。

    resize_gt：渲染图与真值图尺寸不同时的处理。"none" 直接报错；
    其他取值（bicubic/area/lanczos/bilinear）把真值图缩放到渲染图尺寸。
    返回 (均值 dict, 逐张 dict)。
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    lp = LPIPSMetric(lpips_nets, device) if lpips_nets else None
    per_view: dict[str, dict[str, float]] = {}
    it = pairs
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(pairs, desc="render metrics", leave=False)
        except ImportError:
            pass
    for name, rp, gp in it:
        r = load_image(rp, bg)
        gsize = Image.open(gp).size
        if gsize != (r.shape[1], r.shape[0]):
            if resize_gt == "none":
                raise ValueError(f"{name}: 渲染图 {r.shape[1]}x{r.shape[0]} 与真值图 {gsize[0]}x{gsize[1]} 尺寸不同；"
                                 f"确认下采样倍数后用 --resize-gt 指定缩放方式")
            g = load_image(gp, bg, size=(r.shape[1], r.shape[0]), resample=resize_gt)
        else:
            g = load_image(gp, bg)
        rt, gt_ = to_tensor(r, device), to_tensor(g, device)
        v = {"psnr": psnr(rt, gt_), "ssim": ssim(rt, gt_)}
        if lp is not None:
            v.update(lp(rt, gt_))
        per_view[name] = v
    keys = list(next(iter(per_view.values())).keys()) if per_view else []
    mean = {k: float(np.mean([v[k] for v in per_view.values()])) for k in keys}
    mean["num_test_views"] = len(per_view)
    return mean, per_view


def main():
    ap = argparse.ArgumentParser(description="渲染指标：PSNR / SSIM / LPIPS")
    ap.add_argument("--renders", required=True, help="渲染图目录")
    ap.add_argument("--gt", required=True, help="真值图目录")
    ap.add_argument("--by-order", action="store_true", help="按排序顺序配对，而不是按文件名")
    ap.add_argument("--bg", default="0,0,0", help="alpha 合成的背景色，[0,1] 的 r,g,b，默认黑色")
    ap.add_argument("--resize-gt", default="none", choices=["none", *_PIL_RESAMPLE])
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="把均值与逐张结果写成 JSON")
    a = ap.parse_args()
    bg = tuple(float(x) for x in a.bg.split(","))
    pairs = pair_images(a.renders, a.gt, by_order=a.by_order)
    mean, per_view = evaluate_pairs(pairs, a.device, bg, () if a.no_lpips else ("vgg", "alex"), a.resize_gt)
    print(json.dumps(mean, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps({"mean": mean, "per_view": per_view}, indent=2))


if __name__ == "__main__":
    main()
