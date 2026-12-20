#!/usr/bin/env python3
"""T004：前馈几何模型（VGGT、Wat3R、Depth Anything 3）统一推理脚本。

对一个 processed 场景的全部图像推理，输出统一格式：
    poses.txt          每行 文件名 qw qx qy qz tx ty tz（world-to-camera，OpenCV 相机系）
    intrinsics.json    每张图在推理分辨率下的 fx fy cx cy，以及原图分辨率下的值
    depth/<stem>.npy   相机系 z 深度，float32，推理分辨率，与 poses 同一尺度
    conf/<stem>.npy    逐像素置信度，float32
    points.ply         按置信度筛选后的彩色点云
    colmap/sparse/0/   cameras.txt / images.txt / points3D.txt（PINHOLE，原图分辨率）
    meta.json          模型、权重、分辨率、帧数、分块方式、耗时、峰值显存

用法：
    python scripts/feedforward/infer.py --model wat3r --scene $UWGS_DATA/processed/seathru_nerf/Curasao \
        --out $UWGS_OUT/T004/seathru_nerf/Curasao/wat3r

帧数超过 --max-frames 时分块推理：块长 max_frames，相邻块重叠 --overlap 帧，
后一块用重叠帧对齐到前一块（旋转取平均、尺度取重叠帧深度的中值比、平移取相机中心平均差），见 align_chunk()。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
EXTERNAL = REPO / "external"
DATA = Path(os.environ.get("UWGS_DATA", REPO / "data"))
WEIGHTS = {
    "vggt": DATA / "weights" / "VGGT-1B",
    "wat3r": DATA / "weights" / "Wat3R",
    "da3": DATA / "weights" / "DA3-GIANT-1.1",
}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# ----------------------------------------------------------------------------- 模型


class FFModel:
    """统一接口：predict(paths) -> dict(extrinsics[N,4,4] w2c, intrinsics[N,3,3], depth[N,H,W], conf[N,H,W])。"""

    name: str
    resolution_note: str

    def predict(self, paths: list[str]) -> dict:
        raise NotImplementedError


class VGGTFamily(FFModel):
    """VGGT 与 Wat3R 结构相同，预处理统一用 Wat3R 官方评测的 mode='max'（长边 518，两边取 14 的倍数，不裁剪不填充）。"""

    def __init__(self, name: str, device):
        self.name = name
        self.device = device
        sys.path.insert(0, str(EXTERNAL / "Wat3R"))
        if name == "wat3r":
            from wat3r.models.wat3r import Wat3R

            self.model = Wat3R.from_pretrained(str(WEIGHTS["wat3r"]), enable_track=False, enable_point=False)
        else:
            sys.path.insert(0, str(EXTERNAL / "vggt"))
            from vggt.models.vggt import VGGT

            self.model = VGGT.from_pretrained(str(WEIGHTS["vggt"]), enable_track=False, enable_point=False)
        self.model = self.model.to(device).eval()
        self.dtype = torch.bfloat16
        self.resolution_note = "长边 518，mode=max（Wat3R 官方评测预处理）"

    @torch.no_grad()
    def predict(self, paths):
        from wat3r.utils.load_fn import load_and_preprocess_images
        from wat3r.utils.pose_enc import pose_encoding_to_extri_intri

        images = load_and_preprocess_images(paths, mode="max", target_size=518).to(self.device)
        with torch.autocast("cuda", dtype=self.dtype):
            tokens, ps_idx = self.model.aggregator(images[None])
        with torch.autocast("cuda", enabled=False):
            pose_enc = self.model.camera_head(tokens)[-1]
            depth, conf = self.model.depth_head(tokens, images=images[None], patch_start_idx=ps_idx,
                                                frames_chunk_size=8)
        del tokens
        ext, intr = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        n = len(paths)
        e4 = np.tile(np.eye(4), (n, 1, 1))
        e4[:, :3, :] = ext[0].float().cpu().numpy()
        return {
            "extrinsics": e4,
            "intrinsics": intr[0].float().cpu().numpy(),
            "depth": depth[0, ..., 0].float().cpu().numpy(),
            "conf": conf[0].float().cpu().numpy(),
            "hw": tuple(images.shape[-2:]),
        }


class DA3Model(FFModel):
    def __init__(self, device, process_res=504):
        sys.path.insert(0, str(EXTERNAL / "Depth-Anything-3" / "src"))
        from depth_anything_3.api import DepthAnything3

        self.name = "da3"
        self.model = DepthAnything3.from_pretrained(str(WEIGHTS["da3"])).to(device).eval()
        self.process_res = process_res
        self.resolution_note = f"长边 {process_res}，upper_bound_resize（DA3 默认）"

    @torch.no_grad()
    def predict(self, paths):
        pred = self.model.inference(paths, process_res=self.process_res, process_res_method="upper_bound_resize")
        n = len(paths)
        ext = np.asarray(pred.extrinsics, dtype=np.float64)
        if ext.shape[1] == 3:
            e4 = np.tile(np.eye(4), (n, 1, 1))
            e4[:, :3, :] = ext
            ext = e4
        return {
            "extrinsics": ext,
            "intrinsics": np.asarray(pred.intrinsics, dtype=np.float64),
            "depth": np.asarray(pred.depth, dtype=np.float32),
            "conf": np.asarray(pred.conf, dtype=np.float32),
            "hw": tuple(pred.depth.shape[1:3]),
        }


def build_model(name, device):
    if name in ("vggt", "wat3r"):
        return VGGTFamily(name, device)
    if name == "da3":
        return DA3Model(device)
    raise ValueError(name)


# ----------------------------------------------------------------------------- 分块对齐


def c2w(ext):
    return np.linalg.inv(ext)


def align_chunk(prev, cur, prev_idx, cur_idx):
    """求 Sim(3)：X_prev = s R X_cur + t，用 cur 块与 prev 块的重叠帧。返回 (s, R, t) 与诊断信息。"""
    # 尺度：重叠帧上两块深度的中值比（两块的置信度都高于各自中位数的像素）
    ratios = []
    for i, j in zip(prev_idx, cur_idx):
        dp, dc = prev["depth"][i], cur["depth"][j]
        m = (prev["conf"][i] > np.median(prev["conf"][i])) & (cur["conf"][j] > np.median(cur["conf"][j]))
        m &= (dp > 0) & (dc > 0)
        ratios.append(np.median(dp[m] / dc[m]))
    s = float(np.median(ratios))
    # 旋转：各重叠帧 R_prev_c2w R_cur_c2w^T 的弦距离平均（SVD 投影）
    Ms = []
    for i, j in zip(prev_idx, cur_idx):
        Ms.append(c2w(prev["extrinsics"][i])[:3, :3] @ c2w(cur["extrinsics"][j])[:3, :3].T)
    U, _, Vt = np.linalg.svd(np.sum(Ms, axis=0))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    rot_spread = float(np.max([np.degrees(Rotation.from_matrix(M @ R.T).magnitude()) for M in Ms]))
    # 平移：相机中心
    Cp = np.stack([c2w(prev["extrinsics"][i])[:3, 3] for i in prev_idx])
    Cc = np.stack([c2w(cur["extrinsics"][j])[:3, 3] for j in cur_idx])
    t = np.mean(Cp - s * (R @ Cc.T).T, axis=0)
    resid = np.linalg.norm(Cp - (s * (R @ Cc.T).T + t), axis=1)
    span = np.linalg.norm(Cp.max(0) - Cp.min(0)) + 1e-12
    info = {"scale": s, "scale_ratio_spread": float(np.std(ratios) / (np.mean(ratios) + 1e-12)),
            "rot_spread_deg": rot_spread, "center_resid_rel": float(resid.mean() / span)}
    return s, R, t, info


def apply_sim3(pred, s, R, t):
    """把块内结果变换到前一块的世界系：c2w' = [R c2w_R | s R C + t]，深度乘 s。"""
    out = dict(pred)
    exts = []
    for e in pred["extrinsics"]:
        cw = c2w(e)
        cw2 = np.eye(4)
        cw2[:3, :3] = R @ cw[:3, :3]
        cw2[:3, 3] = s * R @ cw[:3, 3] + t
        exts.append(np.linalg.inv(cw2))
    out["extrinsics"] = np.stack(exts)
    out["depth"] = pred["depth"] * s
    return out


def predict_chunked(model, paths, max_frames, overlap):
    n = len(paths)
    if n <= max_frames:
        return model.predict(paths), {"chunked": False}
    step = max_frames - overlap
    starts = list(range(0, n - overlap, step))
    if starts[-1] + max_frames < n:
        starts.append(n - max_frames)
    chunks = []
    for s0 in starts:
        idx = list(range(s0, min(s0 + max_frames, n)))
        chunks.append((idx, model.predict([paths[i] for i in idx])))
        torch.cuda.empty_cache()
    # 依次对齐到第一块
    merged = {k: [None] * n for k in ("extrinsics", "intrinsics", "depth", "conf")}
    infos = []
    prev_idx, prev = chunks[0]
    for k in merged:
        for a, i in enumerate(prev_idx):
            merged[k][i] = prev[k][a]
    for idx, pred in chunks[1:]:
        common = sorted(set(prev_idx) & set(idx))
        s, R, t, info = align_chunk(prev, pred, [prev_idx.index(i) for i in common], [idx.index(i) for i in common])
        pred = apply_sim3(pred, s, R, t)
        info["frames"] = [idx[0], idx[-1]]
        info["overlap"] = len(common)
        infos.append(info)
        for k in merged:
            for a, i in enumerate(idx):
                if i not in common:  # 重叠帧保留前一块的结果
                    merged[k][i] = pred[k][a]
        prev_idx, prev = idx, pred
    out = {k: np.stack(v) for k, v in merged.items()}
    out["hw"] = chunks[0][1]["hw"]
    return out, {"chunked": True, "chunk_size": max_frames, "overlap": overlap,
                 "num_chunks": len(chunks), "align": infos}


# ----------------------------------------------------------------------------- 输出


def write_ply(path, xyz, rgb):
    from plyfile import PlyData, PlyElement

    v = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = xyz.T
    v["red"], v["green"], v["blue"] = rgb.T
    PlyData([PlyElement.describe(v, "vertex")]).write(str(path))


def unproject(depth, K, ext):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, y, depth], -1).reshape(-1, 3)
    cw = c2w(ext)
    return pc @ cw[:3, :3].T + cw[:3, 3]


def save_outputs(out_dir, paths, pred, conf_pct, max_points, seed=0):
    out_dir = Path(out_dir)
    (out_dir / "depth").mkdir(parents=True, exist_ok=True)
    (out_dir / "conf").mkdir(parents=True, exist_ok=True)
    sp = out_dir / "colmap" / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    h, w = pred["hw"]
    names = [Path(p).name for p in paths]

    # 位姿
    with open(out_dir / "poses.txt", "w", encoding="utf-8") as f:
        f.write("# 文件名 qw qx qy qz tx ty tz（world-to-camera，OpenCV 相机系，前馈模型尺度）\n")
        for name, e in zip(names, pred["extrinsics"]):
            qx, qy, qz, qw = Rotation.from_matrix(e[:3, :3]).as_quat()
            t = e[:3, 3]
            f.write(f"{name} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f}\n")

    # 内参（推理分辨率与原图分辨率）
    intr = {}
    orig_sizes = []
    for name, p, K in zip(names, paths, pred["intrinsics"]):
        W0, H0 = Image.open(p).size
        orig_sizes.append((W0, H0))
        sx, sy = W0 / w, H0 / h
        intr[name] = {
            "infer": {"width": w, "height": h, "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                      "cx": float(K[0, 2]), "cy": float(K[1, 2])},
            "orig": {"width": W0, "height": H0, "fx": float(K[0, 0] * sx), "fy": float(K[1, 1] * sy),
                     "cx": float(K[0, 2] * sx), "cy": float(K[1, 2] * sy)},
        }
    json.dump(intr, open(out_dir / "intrinsics.json", "w", encoding="utf-8"), indent=1)

    # 深度、置信度
    for name, d, c in zip(names, pred["depth"], pred["conf"]):
        stem = Path(name).stem
        np.save(out_dir / "depth" / f"{stem}.npy", d.astype(np.float32))
        np.save(out_dir / "conf" / f"{stem}.npy", c.astype(np.float32))

    # 点云：置信度高于全部像素第 conf_pct 百分位，随机下采样到 max_points
    thr = float(np.percentile(pred["conf"], conf_pct))
    xyz_all, rgb_all = [], []
    for p, d, c, K, e in zip(paths, pred["depth"], pred["conf"], pred["intrinsics"], pred["extrinsics"]):
        img = np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC))
        m = (c > thr).reshape(-1) & (d.reshape(-1) > 0)
        xyz_all.append(unproject(d, K, e)[m])
        rgb_all.append(img.reshape(-1, 3)[m])
    xyz = np.concatenate(xyz_all)
    rgb = np.concatenate(rgb_all)
    n_before = len(xyz)
    if len(xyz) > max_points:
        sel = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    write_ply(out_dir / "points.ply", xyz, rgb)

    # COLMAP 文本格式（PINHOLE，原图分辨率，每张图一个相机）
    with open(sp / "cameras.txt", "w", encoding="utf-8") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy\n")
        for i, name in enumerate(names):
            o = intr[name]["orig"]
            f.write(f"{i + 1} PINHOLE {o['width']} {o['height']} {o['fx']:.6f} {o['fy']:.6f} {o['cx']:.6f} {o['cy']:.6f}\n")
    with open(sp / "images.txt", "w", encoding="utf-8") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME，第二行无二维点\n")
        for i, (name, e) in enumerate(zip(names, pred["extrinsics"])):
            qx, qy, qz, qw = Rotation.from_matrix(e[:3, :3]).as_quat()
            t = e[:3, 3]
            f.write(f"{i + 1} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f} {i + 1} {name}\n\n")
    with open(sp / "points3D.txt", "w", encoding="utf-8") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for i, (p, c) in enumerate(zip(xyz, rgb)):
            f.write(f"{i + 1} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]} 0\n")
    return {"conf_threshold": thr, "conf_percentile": conf_pct, "points_before_subsample": int(n_before),
            "points": int(len(xyz)), "orig_resolution": list(orig_sizes[0])}


def list_images(scene):
    d = Path(scene) / "images"
    return sorted(str(p) for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["vggt", "wat3r", "da3"], required=True)
    ap.add_argument("--scene", required=True, help="processed 场景目录（含 images/）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=0, help="单次推理最多帧数，0 表示按模型默认")
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--conf-pct", type=float, default=40.0, help="点云置信度筛选百分位")
    ap.add_argument("--max-points", type=int, default=300000)
    ap.add_argument("--stride", type=int, default=1, help="均匀抽帧间隔（默认用全部帧）")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda")
    paths = list_images(args.scene)[:: args.stride]
    max_frames = args.max_frames or DEFAULT_MAX_FRAMES[args.model]

    t0 = time.time()
    model = build_model(args.model, device)
    t_load = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t1 = time.time()
    pred, chunk_info = predict_chunked(model, paths, max_frames, args.overlap)
    torch.cuda.synchronize()
    t_infer = time.time() - t1
    peak = torch.cuda.max_memory_allocated() / 1024**3
    pinfo = save_outputs(args.out, paths, pred, args.conf_pct, args.max_points)

    meta = {
        "model": args.model,
        "weights": str(WEIGHTS[args.model]),
        "scene": str(Path(args.scene).resolve()),
        "num_frames": len(paths),
        "stride": args.stride,
        "infer_resolution_wh": [int(pred["hw"][1]), int(pred["hw"][0])],
        "preprocess": model.resolution_note,
        "pose_convention": "poses.txt 与 COLMAP 均为 world-to-camera（OpenCV：x 右 y 下 z 前），尺度为模型输出尺度",
        "depth": "相机系 z 深度，与位姿同一尺度",
        "chunking": chunk_info,
        "points": pinfo,
        "load_s": round(t_load, 2),
        "infer_s": round(t_infer, 2),
        "init_min": round(t_infer / 60, 4),
        "peak_mem_gb": round(peak, 3),
        "cmd": " ".join(sys.argv),
    }
    json.dump(meta, open(Path(args.out) / "meta.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("model", "num_frames", "infer_s", "peak_mem_gb")}, ensure_ascii=False))


# 24 GB 显卡单次推理的帧数上限（T004 实测）
DEFAULT_MAX_FRAMES = {"vggt": 300, "wat3r": 300, "da3": 150}  # Wat3R 258 帧峰值 20.1 GB；DA3-Giant 150 帧 20.4 GB，258 帧 OOM

if __name__ == "__main__":
    main()
