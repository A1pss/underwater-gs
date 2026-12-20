#!/usr/bin/env python3
"""T007 对照视图：拆开“前馈位姿”和“前馈稠密点云”两个因素（SOTRUE turbid0、turbid1）。

    da3sub：DA3 位姿 + DA3 点云随机下采样到与真值位姿三角化点（gt）同样点数（种子 0）。
    gtd：   真值位姿 + DA3 点云（用训练帧相机中心 Umeyama Sim3 变到真值坐标系）。
SeaThru-NeRF 四个场景另建 colmapd：COLMAP 位姿 + DA3 点云（同样 Sim3 变到 COLMAP 坐标系）。

点云文件写成 points3D.txt（gtd 的相机沿用真值 cameras.bin / images.bin，转成 txt 一起放），
视图其余部分（images、images_2、划分列表）与 make_views.py 相同。

    python scripts/dir_a/make_ctrl_views.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval.pose_metrics import camera_centers, read_colmap_poses, umeyama  # noqa: E402
from make_views import DATA, T004, V, make  # noqa: E402


def read_points_txt(p: Path):
    xyz, rgb = [], []
    for line in p.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        v = line.split()
        xyz.append([float(x) for x in v[1:4]])
        rgb.append([int(x) for x in v[4:7]])
    return np.array(xyz), np.array(rgb, dtype=np.uint8)


def write_points_txt(p: Path, xyz, rgb):
    with open(p, "w", encoding="utf-8") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]（无观测）\n")
        for i, (x, c) in enumerate(zip(xyz, rgb), 1):
            f.write(f"{i} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {c[0]} {c[1]} {c[2]} 0\n")


def n_points(sparse: Path) -> int:
    import pycolmap
    return len(pycolmap.Reconstruction(str(sparse)).points3D)


def pose_with_dense(ds, sc, init, ref_sparse, da3_sparse, train, test, small=None):
    """ref_sparse 的相机 + DA3 点云（训练帧相机中心 Sim3 对齐到 ref 坐标系）。"""
    import pycolmap
    base = V / ds / sc
    out = base / f"_sparse_{init}"
    out.mkdir(exist_ok=True)
    rec = pycolmap.Reconstruction(str(ref_sparse))
    for pid in list(rec.points3D.keys()):
        rec.delete_point3D(pid)
    rec.write_text(str(out))
    xyz, rgb = read_points_txt(da3_sparse / "points3D.txt")
    pg, pd = read_colmap_poses(ref_sparse), read_colmap_poses(da3_sparse)
    names = [n for n in train if n in pg and n in pd]
    cg = camera_centers(np.stack([pg[n] for n in names]))
    cd = camera_centers(np.stack([pd[n] for n in names]))
    s, R, t = umeyama(cd, cg)
    res = np.linalg.norm((s * cd @ R.T + t) - cg, axis=1)
    write_points_txt(out / "points3D.txt", s * xyz @ R.T + t, rgb)
    make(ds, sc, init, out, train, test, small)
    ext = np.linalg.norm(cg - cg.mean(0), axis=1).mean()
    print(f"{ds}/{sc} {init}: Sim3 s={s:.4f}，相机中心残差 中位 {np.median(res):.4f}（场景尺度 {ext:.4f}）")


def main():
    import json
    import pycolmap
    for sc in ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]:
        sp = json.loads((DATA / "seathru_nerf" / sc / "split.json").read_text())
        pose_with_dense("seathru_nerf", sc, "colmapd", DATA / "seathru_nerf" / sc / "sparse" / "0",
                        T004 / "seathru_nerf" / sc / "da3" / "colmap" / "sparse" / "0", sp["train"], sp["test"])
    if "--seathru-only" in sys.argv:
        return
    for lv in (0, 1):
        sc = f"turbid{lv}_trial1"
        base = V / "sotrue" / sc
        train = (base / "da3" / "train_list.txt").read_text().split()
        test = (base / "da3" / "test_list.txt").read_text().split()
        small = base / "images_2"
        gt_sparse = DATA / "sotrue" / sc / "sparse" / "0"
        da3_sparse = T004 / "sotrue" / sc / "da3" / "colmap" / "sparse" / "0"
        n_gt = n_points(gt_sparse)
        xyz, rgb = read_points_txt(da3_sparse / "points3D.txt")

        # da3sub
        sub = base / "_sparse_da3sub"
        sub.mkdir(exist_ok=True)
        for f in ("cameras.txt", "images.txt"):
            shutil.copy(da3_sparse / f, sub / f)
        idx = np.random.default_rng(0).choice(len(xyz), size=min(n_gt, len(xyz)), replace=False)
        write_points_txt(sub / "points3D.txt", xyz[idx], rgb[idx])
        make("sotrue", sc, "da3sub", sub, train, test, small)

        # gtd
        gtd = base / "_sparse_gtd"
        gtd.mkdir(exist_ok=True)
        rec = pycolmap.Reconstruction(str(gt_sparse))
        for pid in list(rec.points3D.keys()):
            rec.delete_point3D(pid)
        rec.write_text(str(gtd))
        pg, pd = read_colmap_poses(gt_sparse), read_colmap_poses(da3_sparse)
        names = [n for n in train if n in pg and n in pd]
        cg = camera_centers(np.stack([pg[n] for n in names]))
        cd = camera_centers(np.stack([pd[n] for n in names]))
        s, R, t = umeyama(cd, cg)
        res = np.linalg.norm((s * cd @ R.T + t) - cg, axis=1)
        write_points_txt(gtd / "points3D.txt", s * xyz @ R.T + t, rgb)
        make("sotrue", sc, "gtd", gtd, train, test, small)
        ext = np.linalg.norm(cg - cg.mean(0), axis=1).mean()
        print(f"{sc}: gt 点数 {n_gt}，da3sub 点数 {len(idx)}；gtd Sim3 s={s:.4f}，"
              f"相机中心残差 中位 {np.median(res):.4f}（场景尺度 {ext:.4f}）")


if __name__ == "__main__":
    main()
