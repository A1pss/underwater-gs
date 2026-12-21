"""T010：为 uwgs-a2 准备 DA3 深度先验（只用训练视角推理，测试视角不进入前馈模型）。

    source scripts/feedforward/env.sh
    CUDA_VISIBLE_DEVICES=<gpu> python scripts/bench/prior_t010.py --scene scan24_L2 [--dataset seathru_nerf]

1. 建 $UWGS_OUT/T010/data/<scene>/da3_in/images/（只链接 split.json 的 train 图）；
2. scripts/feedforward/infer.py --model da3 推理到 $UWGS_OUT/T010/data/<scene>/da3/；
3. DA3 位姿与真值位姿（sparse/0）的相机中心做 Umeyama Sim(3) 对齐，取尺度 s，把 DA3 深度乘 s 换到真值单位，
   写到 $UWGS_OUT/T010/data/<scene>/prior/{depth,conf}/<stem>.npy（PriorDepthDataset 读这里）；
   对齐信息与先验在训练视角上相对 depth_gt 的 AbsRel 写进 prior/meta.json。
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.pose_metrics import camera_centers, load_poses, umeyama  # noqa: E402

DATA = Path(os.environ.get("UWGS_DATA", REPO / "data"))
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--dataset", default="dtu_water", choices=["dtu_water", "seathru_nerf", "sotrue"])
    a = ap.parse_args()
    S = DATA / "processed" / a.dataset / a.scene
    # SeaThru-NeRF（T011 B4t/B6）：写到 T005 的 PGSR 数据视图下，位姿用 COLMAP（sparse/0），没有深度真值
    # SOTRUE（T012）：写到 T007 的真值位姿视图下（隔帧 258 张），位姿用视图里的 sparse/0
    V = {"dtu_water": OUT / "T010/data" / a.scene, "seathru_nerf": OUT / "T005/data/seathru_nerf" / a.scene,
         "sotrue": OUT / "T007/data/sotrue" / a.scene / "gt"}[a.dataset]
    sp = json.loads((S / "split.json").read_text())
    inp = V / "da3_in"
    (inp / "images").mkdir(parents=True, exist_ok=True)
    for n in sp["train"]:
        d = inp / "images" / n
        if not d.exists():
            d.symlink_to(S / "images" / n)
    ff = V / "da3"
    if not (ff / "poses.txt").exists():
        subprocess.run([sys.executable, str(REPO / "scripts/feedforward/infer.py"), "--model", "da3",
                        "--scene", str(inp), "--out", str(ff)], check=True)
    pred = {Path(k).stem: v for k, v in load_poses(ff / "poses.txt").items()}
    gt_model = V / "sparse" / "0" if a.dataset == "sotrue" else S / "sparse" / "0"
    gt = {Path(k).stem: v for k, v in load_poses(gt_model).items()}
    names = sorted(set(pred) & set(gt))
    cp = camera_centers(np.stack([pred[n] for n in names]))
    cg = camera_centers(np.stack([gt[n] for n in names]))
    s, R, t = umeyama(cp, cg, with_scale=True)
    resid = np.linalg.norm((s * (R @ cp.T)).T + t - cg, axis=1)
    pd = V / "prior"
    (pd / "depth").mkdir(parents=True, exist_ok=True)
    (pd / "conf").mkdir(parents=True, exist_ok=True)
    absrel = []
    from PIL import Image
    for n in names:
        d = np.load(ff / "depth" / f"{n}.npy") * s
        np.save(pd / "depth" / f"{n}.npy", d.astype(np.float32))
        c = ff / "conf" / f"{n}.npy"
        if c.exists():
            np.save(pd / "conf" / f"{n}.npy", np.load(c).astype(np.float32))
        if not (S / "depth_gt").is_dir():
            continue
        g = np.load(S / "depth_gt" / f"{n}.npy")
        dd = np.asarray(Image.fromarray(d).resize((g.shape[1], g.shape[0]), Image.NEAREST))
        m = g > 0
        absrel.append(float(np.mean(np.abs(dd[m] - g[m]) / g[m])))
    meta = {"sim3_scale": float(s), "center_resid_mean": float(resid.mean()),
            "center_resid_rel": float(resid.mean() / np.linalg.norm(cg - cg.mean(0), axis=1).mean()),
            "prior_absrel_train_mean": float(np.mean(absrel)) if absrel else None, "num_views": len(names)}
    (pd / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
