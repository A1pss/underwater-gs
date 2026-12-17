"""Water3D：raw -> processed，可重复运行。

raw/water3d/<scene>/ 来自 https://huggingface.co/datasets/lsxi77777/Water3D ，只下了
  images/  output/images/  output/sparse/  clean_depth_maps/  output/fused.ply
（不含 199 GB 的 output/stereo/）。Wat3R 官方评测脚本可以直接读 raw/water3d。
输出 processed/water3d/<scene>/：
  images/        COLMAP 去畸变后的图像（output/images），软链接
  sparse/0/      官方 COLMAP 结果（output/sparse）
  depth_gt/      清洗过的 COLMAP MVS 深度（clean_depth_maps）转成 .npy float32，无效处为 0。
                 注意：单位是 COLMAP 的任意尺度，不是米
  mesh_gt.ply    官方稠密点云 output/fused.ply，软链接
  split.json     i % 8 == 0 为测试
  meta.json      帧数、分辨率、注册率等
用法：python scripts/data/water3d.py [--scenes cv_1000 ...]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pycolmap

DATA = Path(os.environ.get("UWGS_DATA", "/shares2/mingde/ip/data"))
RAW = DATA / "raw/water3d"
OUT = DATA / "processed/water3d"


def read_colmap_array(path):
    """COLMAP dense 深度图（.bin）：文本头 'w&h&c&' 后接 float32，列优先。"""
    with open(path, "rb") as f:
        header = b""
        amp = 0
        while amp < 3:
            ch = f.read(1)
            header += ch
            amp += ch == b"&"
        w, h, c = map(int, header.decode().strip("&").split("&"))
        arr = np.fromfile(f, np.float32)
    arr = arr.reshape((w, h, c), order="F")
    return np.transpose(arr, (1, 0, 2)).squeeze()


def process(scene):
    src = RAW / scene
    out = OUT / scene
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    os.symlink(src / "output/images", out / "images")
    shutil.copytree(src / "output/sparse", out / "sparse/0")
    rec = pycolmap.Reconstruction(str(out / "sparse/0"))
    reg = sorted(os.path.basename(im.name) for im in rec.images.values())
    n_raw = len(os.listdir(src / "images"))
    names = sorted(os.listdir(src / "output/images"))

    (out / "depth_gt").mkdir()
    n_depth, valid = 0, []
    dshape = None
    for n in reg:
        p = src / "clean_depth_maps" / f"{n}.geometric.bin"
        if not p.exists():
            continue
        d = read_colmap_array(p).astype(np.float32)
        d[~np.isfinite(d) | (d < 0)] = 0
        np.save(out / "depth_gt" / (os.path.splitext(n)[0] + ".npy"), d)
        n_depth += 1
        valid.append(float((d > 0).mean()))
        dshape = d.shape
    if (src / "output/fused.ply").exists():
        os.symlink(src / "output/fused.ply", out / "mesh_gt.ply")
    split = {"train": [n for i, n in enumerate(reg) if i % 8 != 0],
             "test": [n for i, n in enumerate(reg) if i % 8 == 0]}
    (out / "split.json").write_text(json.dumps(split, indent=2))
    cam = next(iter(rec.cameras.values()))
    meta = {
        "dataset": "Water3D",
        "scene": scene,
        "source": "https://huggingface.co/datasets/lsxi77777/Water3D",
        "resolution": [cam.width, cam.height],
        "camera_model": cam.model.name,
        "num_raw_images": n_raw,
        "num_undistorted_images": len(names),
        "num_registered": len(reg),
        "registration_rate": round(len(reg) / n_raw, 4) if n_raw else None,
        "num_depth_gt": n_depth,
        "depth_shape_hw": list(dshape) if dshape else None,
        "depth_valid_ratio_mean": round(float(np.mean(valid)), 4) if valid else None,
        "num_points3D": rec.num_points3D(),
        "units": "COLMAP 任意尺度（深度与位姿同一尺度，非米）",
        "gt": "位姿：官方 COLMAP；深度：官方清洗后的 COLMAP MVS geometric 深度；mesh_gt.ply：COLMAP 稠密融合点云",
        "license": "Apache-2.0（HF 数据集卡）",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(scene, meta["num_raw_images"], meta["num_registered"], meta["num_depth_gt"], meta["resolution"], meta["depth_valid_ratio_mean"])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*")
    a = ap.parse_args()
    scenes = a.scenes or sorted(p.name for p in RAW.iterdir() if p.is_dir() and (p / "output/sparse").is_dir())
    for s in scenes:
        process(s)


if __name__ == "__main__":
    main()
