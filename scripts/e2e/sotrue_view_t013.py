#!/usr/bin/env python3
"""T013：SOTRUE 端到端的 PGSR 数据视图（沿用 T007 的隔帧 129 张与划分，位姿与初始点云取 COLMAP 或 DA3）。

    python scripts/e2e/sotrue_view_t013.py --scene turbid1_trial1 --source colmap|da3

输出 $UWGS_OUT/T013/data/sotrue/<scene>/<source>/：
  images、images_2      链接 T007 视图
  sparse/*              链接 T007 视图 sparse/0 的文件（PGSR 只读 sparse/ 顶层）
  split.json            T007 划分去扩展名，只保留有位姿的帧（COLMAP 在 2 NTU 上漏注册 1 张测试帧、2 张训练帧）
  prior/{depth,conf}    DA3 深度先验：da3 来源直接链接 T007 视图的 prior（与位姿同尺度）；
                        colmap 来源把同一份 DA3 深度按两套相机中心的 Sim(3) 尺度换到 COLMAP 单位
  evalgt/               渲染评测用的真值目录：images 链接 + split.json（只含有位姿的测试帧）
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.pose_metrics import camera_centers, load_poses, umeyama  # noqa: E402

OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--source", required=True, choices=["colmap", "da3"])
    a = ap.parse_args()
    T7 = OUT / "T007" / "data" / "sotrue" / a.scene
    V0 = T7 / a.source
    V = OUT / "T013" / "data" / "sotrue" / a.scene / a.source
    (V / "sparse").mkdir(parents=True, exist_ok=True)
    for n in ("images", "images_2"):
        if not (V / n).exists():
            (V / n).symlink_to((V0 / n).resolve())
    sp0 = (V0 / "sparse" / "0").resolve()
    for f in sp0.iterdir():
        d = V / "sparse" / f.name
        if d.is_symlink() or d.exists():
            d.unlink()
        d.symlink_to(f)
    pose = {Path(k).stem: v for k, v in load_poses(sp0).items()}
    sp = json.loads((V0 / "split.json").read_text())
    tr = [Path(n).stem for n in sp["train"] if Path(n).stem in pose]
    te = [Path(n).stem for n in sp["test"] if Path(n).stem in pose]
    (V / "split.json").write_text(json.dumps({"train": tr, "test": te}, indent=1))
    eg = V / "evalgt"
    eg.mkdir(exist_ok=True)
    if not (eg / "images").exists():
        (eg / "images").symlink_to((V0 / "images").resolve())
    ext = Path(sp["test"][0]).suffix
    (eg / "split.json").write_text(json.dumps({"train": [n + ext for n in tr], "test": [n + ext for n in te]}, indent=1))
    # 先验
    P = T7 / "da3" / "prior"
    pd = V / "prior"
    if a.source == "da3":
        if not pd.exists():
            pd.symlink_to(P.resolve())
        s = 1.0
    else:
        pda3 = {Path(k).stem: v for k, v in load_poses((T7 / "da3" / "sparse" / "0").resolve()).items()}
        names = sorted(set(pda3) & set(pose))
        s, _, _ = umeyama(camera_centers(np.stack([pda3[n] for n in names])),
                          camera_centers(np.stack([pose[n] for n in names])), with_scale=True)
        for k in ("depth", "conf"):
            (pd / k).mkdir(parents=True, exist_ok=True)
        for p in sorted((P / "depth").glob("*.npy")):
            if p.stem not in pose:
                continue
            np.save(pd / "depth" / p.name, (np.load(p) * s).astype(np.float32))
            c = P / "conf" / p.name
            if c.exists():
                np.save(pd / "conf" / p.name, np.load(c).astype(np.float32))
    print(json.dumps({"scene": a.scene, "source": a.source, "train": len(tr), "test": len(te), "prior_scale": float(s)}))


if __name__ == "__main__":
    main()
