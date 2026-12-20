#!/usr/bin/env python3
"""T007：为 nerfstudio 建数据视图 $UWGS_OUT/T007/data/<dataset>/<scene>/<init>/

    images -> processed 场景的 images（软链接）
    sparse/0 -> 对应初始化的 COLMAP 模型（软链接）
    train_list.txt / val_list.txt / test_list.txt（nerfstudio colmap 解析器优先按它们划分）

init：colmap（数据集自带；SOTRUE 为 sparse_sfm/0）、gt（SOTRUE 真值位姿三角化的 sparse/0）、
      da3 / wat3r（T004 的 colmap/sparse/0；SOTRUE 用隔帧 129 张那一份）。
划分：SeaThru-NeRF 用 split.json；SOTRUE 用 T004 隔帧子集（按文件名排序隔一取一），子集内按文件名排序 i % 8 == 0 为测试。

    python scripts/dir_a/make_views.py
"""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("UWGS_DATA", REPO / "data")) / "processed"
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs"))
T004 = OUT / "T004"
V = OUT / "T007" / "data"


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def downscaled(ds, scene, names, f=2):
    """SOTRUE 训练用 2 倍下采样图（PIL BOX 滤波 = 面积平均，与评测时 --resize-gt area 一致），
    放在 $UWGS_OUT/T007/data/<ds>/<scene>/images_<f>/，各视图软链接过去（nerfstudio 读 images_<f>）。"""
    from PIL import Image

    d = V / ds / scene / f"images_{f}"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        if not (d / n).exists():
            im = Image.open(DATA / ds / scene / "images" / n)
            im.resize((im.width // f, im.height // f), Image.BOX).save(d / n)
    return d


def make(ds, scene, init, sparse: Path, train, test, small=None):
    d = V / ds / scene / init
    d.mkdir(parents=True, exist_ok=True)
    link(DATA / ds / scene / "images", d / "images")
    if small is not None:
        link(small, d / "images_2")
    link(sparse, d / "sparse" / "0")
    (d / "train_list.txt").write_text("\n".join(train) + "\n")
    (d / "val_list.txt").write_text("\n".join(test) + "\n")
    (d / "test_list.txt").write_text("\n".join(test) + "\n")
    # 统一评测 eval.run_eval --gt 用：读 <gt>/images 与 <gt>/split.json
    (d / "split.json").write_text(json.dumps({"train": train, "test": test}, indent=1))
    return d


def main():
    made = []
    for sc in ["Curasao", "IUI3-RedSea", "JapaneseGradens-RedSea", "Panama"]:
        sp = json.loads((DATA / "seathru_nerf" / sc / "split.json").read_text())
        inits = {"colmap": DATA / "seathru_nerf" / sc / "sparse" / "0"}
        for m in ["da3", "wat3r"]:
            inits[m] = T004 / "seathru_nerf" / sc / m / "colmap" / "sparse" / "0"
        for k, s in inits.items():
            made.append(make("seathru_nerf", sc, k, s, sp["train"], sp["test"]))
    for lv in range(6):
        sc = f"turbid{lv}_trial1"
        names = sorted(p.name for p in (DATA / "sotrue" / sc / "images").iterdir())[::2]
        test = [n for i, n in enumerate(names) if i % 8 == 0]
        train = [n for i, n in enumerate(names) if i % 8 != 0]
        small = downscaled("sotrue", sc, names)
        inits = {"gt": DATA / "sotrue" / sc / "sparse" / "0"}
        if (DATA / "sotrue" / sc / "sparse_sfm" / "0" / "images.bin").exists() and lv <= 1:
            inits["colmap"] = DATA / "sotrue" / sc / "sparse_sfm" / "0"
        inits["da3"] = T004 / "sotrue" / sc / "da3" / "colmap" / "sparse" / "0"
        for k, s in inits.items():
            if k == "colmap":  # COLMAP 未注册的帧不能进列表
                from eval.pose_metrics import read_colmap_poses
                reg = set(read_colmap_poses(s))
                tr, te = [n for n in train if n in reg], [n for n in test if n in reg]
                made.append(make("sotrue", sc, k, s, tr, te, small))
                if len(te) < len(test):
                    print(f"注意：{sc} COLMAP 测试帧 {len(te)}/{len(test)}，训练帧 {len(tr)}/{len(train)}")
            else:
                made.append(make("sotrue", sc, k, s, train, test, small))
    # FLSea-VI（T008）：原分辨率，划分用 split.json（i % 8 == 0 测试）；只建 da3 视图
    for sc in ["coral_table_loop", "sub_pier", "tiny_canyon", "u_canyon"]:
        sp = json.loads((DATA / "flsea_vi" / sc / "split.json").read_text())
        made.append(make("flsea_vi", sc, "da3", T004 / "flsea_vi" / sc / "da3" / "colmap" / "sparse" / "0",
                         sp["train"], sp["test"]))
    # T008：da3 视图加 prior -> T004 的 DA3 输出目录（depth/、conf/）
    for d in made:
        if d.name == "da3":
            link(T004 / d.parent.parent.name / d.parent.name / "da3", d / "prior")
    # SOTRUE 评测视图（与初始化无关，测试集取全部隔帧子集的 i%8==0）：$UWGS_OUT/T007/data/sotrue/<scene>/gt 即可
    print(len(made), "个视图 ->", V)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(REPO))
    main()
