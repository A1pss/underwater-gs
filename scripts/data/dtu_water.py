"""T009：合成水下 DTU（DTU-Water）。在 processed/dtu/<scan>/ 上按水下成像模型“加水”，几何真值不变。

成像模型（线性 RGB，逐通道）：I = J·exp(−β_D z) + B∞·(1 − exp(−β_B z))，z 为相机到表面的距离（米）；
掩膜外视为开阔水体（z = ∞，像素 = B∞）。档位 c：β_D = c·BETA_D、β_B = c·BETA_B。参数见 tasks/T009-dtu-water.md。

步骤：
  1. 真值深度：stl 点云（毫米）用 cameras.npz 的 world_mat 投影，半分辨率 z 缓冲 + 遮挡清理（见 render_depth）；
     存 processed/dtu/<scan>/depth_gt/<name>.npy（只含真值像素，评测深度指标用）和 depth_fill/<name>.npy
     （补全后，只用于合成图像），均为归一化坐标（毫米深度 / scale_mat 尺度，与 sparse/0 一致；0 = 无效）；
     depth_gt_info.json 记录掩膜内直接命中、遮挡清理、小孔填补、修补的比例。
  2. 生成 processed/dtu_water/<scan>_L<k>/：images（RGB，不带 alpha：原版 3DGS 读到 alpha 会把背景涂黑，掩膜单独放在 mask/）、depth_gt、mask、sparse、
     cameras.npz、gt、split.json（i % 8 == 0 为测试，其余训练）、meta.json。

用法（uwgs-gs 环境）：
  python scripts/data/dtu_water.py [--scans scan24 ...] [--levels 0 1 2 3] [--check]
  --check：把真值深度反投影回点云，与 stl 比 Chamfer（毫米），写进 depth_gt_info.json。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

DATA = Path(os.environ.get("UWGS_DATA", "/shares2/mingde/ip/data"))
SRC = DATA / "processed/dtu"
DST = DATA / "processed/dtu_water"

SCANS = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
LEVELS = {0: 0.0, 1: 0.75, 2: 1.5, 3: 3.0}
BETA_D = np.array([1.00, 0.55, 0.45])   # R G B，单位 1/m（乘 c）
BETA_B = np.array([0.35, 0.55, 0.65])
B_INF = np.array([0.05, 0.35, 0.45])    # 线性 RGB


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def load_stl(scan_dir: Path) -> np.ndarray:
    import open3d as o3d
    p = next((scan_dir / "gt").glob("stl*_total.ply"))
    return np.asarray(o3d.io.read_point_cloud(str(p)).points, dtype=np.float64)


def render_depth(pts_mm: np.ndarray, P: np.ndarray, H: int, W: int, mask: np.ndarray, ds: int = 2):
    """返回（真值深度，补全深度）两张全分辨率毫米 z 深度图（0 = 无效）与各类像素比例。

    在 1/ds 分辨率上做 z 缓冲（每个低分辨率像素取落入其中的最近点；stl 点间距约 0.2 mm，全分辨率约一像素
    一个点，降一半后近处表面基本连续，远处表面的点不容易从缝里“漏”过来），再做一次遮挡清理：比 5×5 邻域
    中值深 3 mm 以上的像素视为漏过来的远处点，换成中值。真值深度只保留直接命中的像素；补全深度再用最近
    有效值补小孔、cv2.inpaint 补大块缺失，只用于合成图像。最后最近邻放大回全分辨率。
    """
    h, w = H // ds, W // ds
    ph = pts_mm @ P[:3, :3].T + P[:3, 3]
    z = ph[:, 2]
    ok = z > 1e-6
    u = ph[ok, 0] / z[ok] / ds; v = ph[ok, 1] / z[ok] / ds; z = z[ok]
    ui = np.floor(u + 0.5 / ds).astype(np.int64); vi = np.floor(v + 0.5 / ds).astype(np.int64)
    m = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    D = np.full(h * w, np.inf)
    np.minimum.at(D, vi[m] * w + ui[m], z[m])
    D = D.reshape(h, w)
    mk = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    hit = np.isfinite(D) & mk
    D[~hit] = 0
    # 遮挡清理
    med = _nanmedian5(np.where(hit, D, np.nan))
    leak = hit & np.isfinite(med) & (D - med > 3.0)
    D[leak] = med[leak]
    Dgt = D.copy()
    # 补全
    hole = mk & ~hit
    dist, (iy, ix) = ndimage.distance_transform_edt(~hit, return_indices=True)
    small = hole & (dist <= 2)
    Df = D.copy()
    Df[small] = D[iy[small], ix[small]]
    big = hole & ~small
    if big.any():
        lo, hi = D[hit].min(), D[hit].max()
        f = np.where(Df > 0, (Df - lo) / max(hi - lo, 1e-6), 0).astype(np.float32)
        filled = cv2.inpaint(f, big.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        Df[big] = filled[big] * (hi - lo) + lo
    up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float64)
    Dgt, Df = up(Dgt) * mask, up(Df) * mask
    n = max(mk.sum(), 1)
    info = {"hit": float(hit.sum() / n), "leak_fixed": float(leak.sum() / n),
            "small_fill": float(small.sum() / n), "inpaint": float(big.sum() / n)}
    return Dgt, Df, info


def _nanmedian5(x: np.ndarray) -> np.ndarray:
    """5×5 邻域 nan 中值（用滑窗视图，比 generic_filter 快得多）。"""
    from numpy.lib.stride_tricks import sliding_window_view
    xp = np.pad(x, 2, constant_values=np.nan)
    win = sliding_window_view(xp, (5, 5)).reshape(x.shape[0], x.shape[1], 25)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(win, axis=2)


def backproject(D_mm: np.ndarray, P: np.ndarray, step: int = 2) -> np.ndarray:
    H, W = D_mm.shape
    vs, us = np.mgrid[0:H:step, 0:W:step]
    d = D_mm[vs, us]
    m = d > 0
    uvz = np.stack([us[m] * d[m], vs[m] * d[m], d[m]], 1)
    Pinv = np.linalg.inv(P)
    xyz1 = np.concatenate([uvz, np.ones((len(uvz), 1))], 1) @ Pinv.T
    return xyz1[:, :3]


def depth_gt(scan: int, check: bool):
    sd = SRC / f"scan{scan}"
    out = sd / "depth_gt"
    info_p = sd / "depth_gt_info.json"
    names = sorted(p.stem for p in (sd / "images").glob("*.png"))
    if info_p.exists() and len(list(out.glob("*.npy"))) == len(names) and not check:
        return
    out.mkdir(exist_ok=True)
    outf = sd / "depth_fill"
    outf.mkdir(exist_ok=True)
    cams = np.load(sd / "cameras.npz")
    scale = float(cams["scale_mat_0"][0, 0])
    pts = load_stl(sd)
    infos, chamfers = {}, []
    for i, nm in enumerate(names):
        rgba = np.asarray(Image.open(sd / "images" / f"{nm}.png"))
        H, W = rgba.shape[:2]
        mask = rgba[..., 3] > 127
        P = cams[f"world_mat_{i}"].astype(np.float64)
        D, Df, inf = render_depth(pts, P, H, W, mask)
        np.save(out / f"{nm}.npy", (D / scale).astype(np.float32))
        np.save(outf / f"{nm}.npy", (Df / scale).astype(np.float32))
        infos[nm] = inf
        if check and i % 6 == 0:
            from scipy.spatial import cKDTree
            # 只看真值像素（补全区域本来就没有真值）
            q = backproject(D, P, step=3)
            dd, _ = cKDTree(pts).query(q, k=1, workers=8)
            chamfers.append(float(np.mean(np.minimum(dd, 20.0))))
    summ = {k: float(np.mean([v[k] for v in infos.values()])) for k in ["hit", "leak_fixed", "small_fill", "inpaint"]}
    res = {"scale_mm_per_unit": scale, "mean_fraction_in_mask": summ, "per_view": infos}
    if chamfers:
        res["backproject_to_stl_mm"] = float(np.mean(chamfers))
    info_p.write_text(json.dumps(res, indent=1))
    print(f"scan{scan} 真值深度：{summ}" + (f"，反投影到 stl 平均距离 {res['backproject_to_stl_mm']:.3f} mm" if chamfers else ""))


def make_water(scan: int, level: int):
    sd = SRC / f"scan{scan}"
    od = DST / f"scan{scan}_L{level}"
    (od / "images").mkdir(parents=True, exist_ok=True)
    c = LEVELS[level]
    bd, bb = c * BETA_D, c * BETA_B
    cams = np.load(sd / "cameras.npz")
    scale = float(cams["scale_mat_0"][0, 0])
    names = sorted(p.stem for p in (sd / "images").glob("*.png"))
    trans = {}
    for nm in names:
        rgba = np.asarray(Image.open(sd / "images" / f"{nm}.png"))
        mask = rgba[..., 3] > 127
        J = srgb_to_lin(rgba[..., :3].astype(np.float64) / 255.0)
        zm = np.load(sd / "depth_fill" / f"{nm}.npy").astype(np.float64) * scale / 1000.0   # 米
        fg = (mask & (zm > 0))[..., None]
        z = np.where(fg, zm[..., None], 0.0)
        Td = np.exp(-bd * z)
        Tb = np.exp(-bb * z)
        I = J * Td + B_INF * (1 - Tb)
        I = np.where(fg, I, B_INF)   # 掩膜外：开阔水体（z = ∞）
        rgb = (lin_to_srgb(I) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(rgb).save(od / "images" / f"{nm}.png")
        trans[nm] = [float(x) for x in Td[mask[..., None].repeat(3, 2)].reshape(-1, 3).mean(0)] if mask.any() else None
    for name in ["sparse", "mask", "gt", "depth_gt", "depth_fill"]:
        dst = od / name
        if not dst.exists():
            dst.symlink_to(sd / name)
    write_split(od)
    for name in ["cameras.npz", "poses_gt.txt"]:
        dst = od / name
        if not dst.exists():
            dst.symlink_to(sd / name)
    tv = np.array([t for t in trans.values() if t is not None])
    meta = {
        "dataset": "DTU-Water（T009 合成）", "scene": f"scan{scan}_L{level}", "source": str(sd),
        "model": "I = J·exp(−β_D z) + B∞·(1 − exp(−β_B z))，线性 RGB，z 为米；掩膜外 = B∞",
        "level": level, "c": c, "beta_D": bd.tolist(), "beta_B": bb.tolist(), "B_inf_linear": B_INF.tolist(),
        "mean_transmission_rgb": tv.mean(0).tolist() if len(tv) else None,
        "per_view_transmission_rgb": trans,
        "depth_gt_units": "归一化坐标（与 sparse/0 一致），乘 cameras.npz 的 scale_mat 尺度得毫米",
        "license": "DTU MVS 数据集，仅限学术研究",
    }
    (od / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"scan{scan}_L{level}：平均透射率 RGB {np.round(meta['mean_transmission_rgb'], 3).tolist() if len(tv) else None}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", nargs="+", type=int, default=SCANS)
    ap.add_argument("--levels", nargs="+", type=int, default=list(LEVELS))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--depth-only", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="只做 finalize()")
    a = ap.parse_args()
    if a.finalize:
        finalize()
        return
    for s in a.scans:
        depth_gt(s, a.check)
        if a.depth_only:
            continue
        for l in a.levels:
            make_water(s, l)



def write_split(od: Path):
    """dtu_water 的划分：按文件名排序 i % 8 == 0 为测试，其余训练（与 processed/dtu 的“全部训练”不同）。"""
    names = sorted(p.name for p in (od / "images").glob("*.png"))
    sp = {"train": [n for i, n in enumerate(names) if i % 8 != 0], "test": names[::8],
          "note": "T009/T010：i % 8 == 0 为测试，训练只用其余视角（几何也只用训练视角）"}
    p = od / "split.json"
    if p.is_symlink():
        p.unlink()
    p.write_text(json.dumps(sp, indent=1))


def finalize(root: Path = DST):
    """一次性修正早期生成的目录：RGBA → RGB，split.json 软链接 → 独立划分。"""
    for od in sorted(root.glob("scan*_L*")):
        for p in sorted((od / "images").glob("*.png")):
            im = Image.open(p)
            if im.mode == "RGBA":
                im.convert("RGB").save(p)
        write_split(od)


if __name__ == "__main__":
    main()
