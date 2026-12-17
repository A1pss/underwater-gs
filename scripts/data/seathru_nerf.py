"""SeaThru-NeRF：raw -> processed，可重复运行。

输出两份：
  processed/seathru_nerf/<scene>/            去畸变版（默认使用）：COLMAP image_undistorter 结果，PINHOLE 相机
  processed/seathru_nerf_distorted/<scene>/  原始版：原图 + 官方 OPENCV 相机的 sparse/0
测试划分：按文件名排序，下标 i % 8 == 0 为测试集（与 SeaThru-NeRF / WaterSplatting 一致）。

用法（uwgs-ff 环境里有 pycolmap 4.x）：
  python scripts/data/seathru_nerf.py
"""
import json
import os
import shutil
import zipfile
from pathlib import Path

import pycolmap

DATA = Path(os.environ.get("UWGS_DATA", "/shares2/mingde/ip/data"))
RAW = DATA / "raw/seathru_nerf"
ZIP = RAW / "SeathruNeRF_dataset.zip"
SRC = RAW / "SeathruNeRF_dataset"
OUT_U = DATA / "processed/seathru_nerf"
OUT_D = DATA / "processed/seathru_nerf_distorted"
SCENES = ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]
URL = "https://drive.google.com/uc?export=download&id=1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT"


def image_dir(scene_dir: Path) -> Path:
    # IUI3-RedSea 的目录名是 Images_wb，其余是 images_wb
    return next(p for p in scene_dir.iterdir() if p.name.lower() == "images_wb")


def make_split(names):
    names = sorted(names)
    return {"train": [n for i, n in enumerate(names) if i % 8 != 0],
            "test": [n for i, n in enumerate(names) if i % 8 == 0]}


def write_meta(out: Path, scene: str, rec: pycolmap.Reconstruction, undistorted: bool):
    cam = next(iter(rec.cameras.values()))
    meta = {
        "dataset": "SeaThru-NeRF",
        "scene": scene,
        "source": URL,
        "project_page": "https://sea-thru-nerf.github.io/",
        "images": "images_wb：作者缩放并全局白平衡后的 PNG",
        "resolution": [cam.width, cam.height],
        "downsample": 1,
        "camera_model": cam.model.name,
        "undistorted": undistorted,
        "num_images": rec.num_reg_images(),
        "num_points3D": rec.num_points3D(),
        "registration_rate": 1.0,
        "units": "COLMAP 任意尺度，无度量单位",
        "split": "按文件名排序，i % 8 == 0 为测试",
        "gt": "无深度、位姿、网格真值；位姿为官方 COLMAP 结果",
        "license": "仅限学术研究；照片版权归 Matan Yuval",
    }
    if undistorted:
        meta["note"] = "pycolmap.undistort_images（等价 colmap image_undistorter, output_type=COLMAP）由官方 sparse/0 生成"
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def process(scene: str):
    sdir = SRC / scene
    imgs = image_dir(sdir)
    rec = pycolmap.Reconstruction(str(sdir / "sparse/0"))
    names = [im.name for im in rec.images.values()]
    assert sorted(names) == sorted(os.listdir(imgs)), f"{scene}: sparse 与图像不一致"
    split = make_split(names)

    # 原始版
    d = OUT_D / scene
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(imgs, d / "images")
    shutil.copytree(sdir / "sparse/0", d / "sparse/0")
    shutil.copy2(sdir / "poses_bounds.npy", d / "poses_bounds.npy")
    (d / "split.json").write_text(json.dumps(split, indent=2))
    write_meta(d, scene, rec, undistorted=False)

    # 去畸变版
    u = OUT_U / scene
    if u.exists():
        shutil.rmtree(u)
    u.mkdir(parents=True)
    pycolmap.undistort_images(str(u), str(sdir / "sparse/0"), str(imgs), output_type="COLMAP")
    (u / "sparse/0").mkdir()
    for f in list((u / "sparse").iterdir()):
        if f.is_file():
            shutil.move(str(f), u / "sparse/0" / f.name)
    shutil.rmtree(u / "stereo", ignore_errors=True)
    for f in ("run-colmap-geometric.sh", "run-colmap-photometric.sh"):
        (u / f).unlink(missing_ok=True)
    urec = pycolmap.Reconstruction(str(u / "sparse/0"))
    assert sorted(im.name for im in urec.images.values()) == sorted(os.listdir(u / "images"))
    (u / "split.json").write_text(json.dumps(split, indent=2))
    write_meta(u, scene, urec, undistorted=True)
    cam = next(iter(urec.cameras.values()))
    print(f"{scene}: {len(names)} 张，测试 {len(split['test'])} 张，去畸变后 {cam.model.name} {cam.width}x{cam.height}")


def main():
    if not SRC.exists():
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(RAW)
    for s in SCENES:
        process(s)


if __name__ == "__main__":
    main()
