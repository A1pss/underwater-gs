"""DTU（空气中，2DGS 预处理版）：raw -> processed，可重复运行。

raw/dtu/ 下需要：
  dtu.tar.gz      2DGS 预处理版（https://drive.google.com/file/d/1ODiOu72tAGPTnhVn0cFZ9MvymDgcoHxQ）
  SampleSet.zip   DTU 官方，评测用观测掩膜 ObsMask（可选，缺了就跳过真值）
  Points.zip      DTU 官方，stl 真值点云（可选）
输出 processed/dtu/<scan>/：
  images/        RGBA PNG，alpha 是物体掩膜（2DGS 约定：训练只用 RGB，alpha 只在评测用）
  sparse/0/      COLMAP，位姿是 DTU 真值（2DGS 用 cameras.npz 的真值位姿三角化得到）
  cameras.npz    IDR/NeuS 格式真值相机（world_mat、scale_mat），2DGS/PGSR 的 DTU 评测脚本要用
  mask/          物体掩膜
  poses_gt.txt   与 sparse/0 一致的真值位姿（world-to-camera）
  split.json     DTU 惯例全部图像训练；另给 i % 8 == 0 的 test 供渲染指标使用
  gt/            ObsMask<scan>_10.mat、Plane<scan>.mat、stl<scan>_total.ply（若官方真值已下载）
用法：python scripts/data/dtu.py [--scans scan24 scan37 scan105]
"""
import argparse
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pycolmap

DATA = Path(os.environ.get("UWGS_DATA", "/shares2/mingde/ip/data"))
RAW = DATA / "raw/dtu"
OUT = DATA / "processed/dtu"


def extract_scans(scans):
    need = [s for s in scans if not (RAW / "DTU" / s / "sparse/0/images.bin").exists()]
    if not need:
        return
    with tarfile.open(RAW / "dtu.tar.gz") as t:
        members = [m for m in t.getmembers()
                   if any(m.name.startswith(f"DTU/{s}/") or m.name == f"DTU/{s}" for s in need) or m.name == "DTU/README.md"]
        t.extractall(RAW, members=members)


def extract_gt(scans):
    """从官方 zip 里只解出这几个 scan 的真值文件。返回 {scan: {name: path}}。"""
    gt_dir = RAW / "official"
    found = {s: {} for s in scans}
    nums = {s: int(s.replace("scan", "")) for s in scans}
    for zname, patterns in [("SampleSet.zip", ["ObsMask{n}_10.mat", "Plane{n}.mat"]),
                            ("Points.zip", ["stl{n:03d}_total.ply"])]:
        zp = RAW / zname
        if not zp.exists():
            continue
        try:
            z = zipfile.ZipFile(zp)
        except zipfile.BadZipFile:
            print(f"{zname} 还没下完或已损坏，跳过")
            continue
        names = z.namelist()
        for s, n in nums.items():
            for pat in patterns:
                fn = pat.format(n=n)
                hit = [x for x in names if x.endswith("/" + fn)]
                if hit:
                    dst = gt_dir / fn
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(hit[0]) as src, open(dst, "wb") as f:
                            shutil.copyfileobj(src, f)
                    found[s][fn] = dst
    return found


def process(scan, gt):
    src = RAW / "DTU" / scan
    out = OUT / scan
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(src / "images", out / "images")
    shutil.copytree(src / "mask", out / "mask")
    (out / "sparse/0").mkdir(parents=True)
    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        shutil.copy2(src / "sparse/0" / f, out / "sparse/0" / f)
    shutil.copy2(src / "cameras.npz", out / "cameras.npz")

    rec = pycolmap.Reconstruction(str(out / "sparse/0"))
    names = sorted(im.name for im in rec.images.values())
    assert names == sorted(os.listdir(out / "images")), f"{scan}: sparse 与图像不一致"
    with open(out / "poses_gt.txt", "w") as f:
        f.write("# 文件名 qw qx qy qz tx ty tz（world-to-camera，DTU 真值，归一化坐标系同 sparse/0，乘 scale_mat_0 回到毫米）\n")
        for im in sorted(rec.images.values(), key=lambda x: x.name):
            T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            qx, qy, qz, qw = T.rotation.quat  # pycolmap: xyzw
            tx, ty, tz = T.translation
            f.write(f"{im.name} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {tx:.10f} {ty:.10f} {tz:.10f}\n")
    split = {"train": names, "test": [n for i, n in enumerate(names) if i % 8 == 0],
             "note": "DTU 几何评测惯例：全部图像参与训练；test 只用于需要渲染指标时（此时训练集应去掉 test）"}
    (out / "split.json").write_text(json.dumps(split, indent=2, ensure_ascii=False))
    if gt:
        (out / "gt").mkdir()
        for fn, p in gt.items():
            os.symlink(p, out / "gt" / fn)
    cam = next(iter(rec.cameras.values()))
    meta = {
        "dataset": "DTU (2DGS preprocessed)",
        "scene": scan,
        "source": "https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9 (dtu.tar.gz)",
        "gt_source": "https://roboimagedata.compute.dtu.dk/?page_id=36 (SampleSet, Points)",
        "resolution": [cam.width, cam.height],
        "camera_model": cam.model.name,
        "downsample": 1,
        "num_images": len(names),
        "registration_rate": 1.0,
        "units": "sparse/0 与 poses_gt 在归一化坐标系（物体约在单位球内）；乘 cameras.npz 的 scale_mat_0 回到 DTU 真值点云的毫米坐标",
        "images_note": "RGBA，alpha 为物体掩膜",
        "gt": sorted(gt) if gt else "官方真值未下载",
        "license": "DTU MVS 数据集，仅限学术研究",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"{scan}: {len(names)} 张 {cam.model.name} {cam.width}x{cam.height}，真值 {sorted(gt) if gt else '无'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", nargs="+", default=["scan24", "scan37", "scan105"])
    a = ap.parse_args()
    extract_scans(a.scans)
    gt = extract_gt(a.scans)
    for s in a.scans:
        process(s, gt.get(s, {}))


if __name__ == "__main__":
    main()
