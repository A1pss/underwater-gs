"""统一评测总入口，写出 metrics.json（格式见 docs/metrics.md 第 5 节）。

示例：
    python -m eval.run_eval --task T003 --dataset seathru_nerf --scene Curasao --method 3dgs \
        --pred $UWGS_OUT/T003/seathru_nerf/Curasao/3dgs --gt $UWGS_DATA/processed/seathru_nerf/Curasao

约定：
- 渲染图在 <pred>/renders/，文件名与真值图同名（扩展名可不同）；
- 真值图在 <gt>/images/，测试集取 <gt>/split.json 的 "test"；
- 效率指标从 <pred>/efficiency.json 读取（由 eval.efficiency 写出），也可用命令行参数覆盖；
- 已有 metrics.json 时合并更新（第二期的位姿、几何指标会写进同一个文件）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from eval import efficiency as eff_mod
from eval import render_metrics as rm

METRIC_KEYS = ["psnr", "ssim", "lpips_vgg", "lpips_alex"]
EFF_KEYS = ["train_min", "init_min", "fps", "peak_mem_gb", "num_gaussians"]


def load_split(gt_dir: Path) -> dict:
    p = gt_dir / "split.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在，无法确定测试集")
    return json.loads(p.read_text())


def find_gaussian_file(pred: Path) -> Path | None:
    """在方法输出目录里找最后一次保存的高斯：3DGS 系 point_cloud.ply 或 nerfstudio 的 .ckpt。"""
    ply = eff_mod.latest_file(pred, "point_cloud.ply")
    if ply is not None:
        return ply
    return eff_mod.latest_file(pred, "step-*.ckpt")


def eval_render(a, pred: Path, gt: Path) -> tuple[dict, dict, dict]:
    split = load_split(gt)
    test = split["test"]
    renders_dir = pred / a.renders_subdir
    gt_dir = gt / a.gt_subdir
    pairs = rm.pair_images(renders_dir, gt_dir, names=test, by_order=a.by_order)
    bg = tuple(float(x) for x in a.bg.split(","))
    mean, per_view = rm.evaluate_pairs(pairs, a.device, bg, ("vgg", "alex"), a.resize_gt)
    w, h = Image.open(pairs[0][1]).size
    gw, gh = Image.open(pairs[0][2]).size
    info = {
        "num_test_views": mean.pop("num_test_views"),
        "eval_resolution": [w, h],
        "gt_resolution": [gw, gh],
        "downsample": round(gw / w, 4),
        "resize_gt": a.resize_gt if (w, h) != (gw, gh) else "none",
        "gt_dir": str(gt_dir),
        "pairing": "by_order" if a.by_order else "by_name",
    }
    return mean, per_view, info


def main(argv=None):
    ap = argparse.ArgumentParser(description="统一评测总入口")
    ap.add_argument("--task", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--pred", required=True, help="方法输出目录 $UWGS_OUT/<task>/<dataset>/<scene>/<method>")
    ap.add_argument("--gt", required=True, help="processed 场景目录 $UWGS_DATA/processed/<dataset>/<scene>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metrics", default="render,efficiency",
                    help="逗号分隔：render, efficiency（pose、depth、mesh 第二期加入）")
    ap.add_argument("--renders-subdir", default="renders")
    ap.add_argument("--gt-subdir", default="images", help="真值图子目录，例如已预先下采样的 images_2")
    ap.add_argument("--by-order", action="store_true", help="渲染图按排序顺序与测试集配对（文件名不一致时）")
    ap.add_argument("--resize-gt", default="none", choices=["none", "bicubic", "area", "lanczos", "bilinear"],
                    help="渲染分辨率低于真值图时，把真值图缩放到渲染分辨率的方式；默认不缩放、尺寸不同报错")
    ap.add_argument("--bg", default="0,0,0", help="alpha 合成背景色，按数据集约定")
    ap.add_argument("--device", default=None)
    # 手动覆盖效率字段
    ap.add_argument("--train-min", type=float)
    ap.add_argument("--init-min", type=float)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--peak-mem-gb", type=float)
    ap.add_argument("--num-gaussians", type=int)
    ap.add_argument("--notes", default=None)
    ap.add_argument("--out", default=None, help="默认 <pred>/metrics.json")
    a = ap.parse_args(argv)

    pred, gt = Path(a.pred), Path(a.gt)
    out = Path(a.out) if a.out else pred / "metrics.json"
    want = {m.strip() for m in a.metrics.split(",") if m.strip()}
    unknown = want - {"render", "efficiency"}
    if unknown:
        raise SystemExit(f"暂不支持的指标组：{sorted(unknown)}（第二期实现）")

    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"task": a.task, "dataset": a.dataset, "scene": a.scene, "method": a.method, "seed": a.seed})
    res.setdefault("metrics", {})
    res.setdefault("efficiency", {})
    res.setdefault("eval_info", {})

    if "render" in want:
        mean, per_view, info = eval_render(a, pred, gt)
        res["metrics"].update({k: mean[k] for k in METRIC_KEYS if k in mean})
        res["eval_info"]["render"] = info
        (pred / "per_view_render.json").write_text(json.dumps(per_view, indent=2))

    if "efficiency" in want:
        e = {k: v for k, v in eff_mod.load_efficiency(pred).items() if k in EFF_KEYS}
        if "num_gaussians" not in e:
            gf = find_gaussian_file(pred)
            if gf is not None:
                e["num_gaussians"] = eff_mod.count_gaussians(gf)
                res["eval_info"]["num_gaussians_from"] = str(gf.relative_to(pred))
        for k in EFF_KEYS:
            v = getattr(a, k)
            if v is not None:
                e[k] = v
        res["efficiency"].update(e)

    if a.notes:
        res["notes"] = a.notes
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({"metrics": res["metrics"], "efficiency": res["efficiency"]}, indent=2))
    print(f"-> {out}")
    return res


if __name__ == "__main__":
    main()
