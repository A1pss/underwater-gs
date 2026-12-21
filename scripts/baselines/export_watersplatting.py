"""T003：WaterSplatting 模型在测试视角导出渲染图、复原图、期望深度、介质参数，并测 FPS。

在 uwgs-ws 环境、external/water-splatting 目录下运行：
    python /shares2/mingde/ip/scripts/baselines/export_watersplatting.py --config <.../config.yml> --out <方法输出目录>

输出（<out>/ 下）：
- renders/<name>.png   带水完整渲染 rgb = rgb_object + rgb_medium，clamp 到 [0,1]（与其 get_image_metrics_and_images 一致），无损 PNG
- restored/<name>.png  去水复原图 rgb_clear_clamp（即不经过介质衰减的物体颜色，clamp 到 [0,1]）
- depth/<name>.npy     期望深度 Σw z / Σw（WaterSplatting 自己的 depth 输出），已除以 dataparser 尺度换回 COLMAP 单位；Σw = 0 处为该图最大值
- medium.json          介质参数：σ_attn、σ_bs、c_med 由方向 MLP 给出、随视线方向变化，这里报测试视角全部像素的均值与标准差；
                       σ 已换算到 COLMAP 单位长度（σ_colmap = σ_ns × scale）
- efficiency.json      fps（完整前向 get_outputs）、num_gaussians
- intrinsics.json      每张图在渲染分辨率下的 fx fy cx cy（T010 加，统一 TSDF 用）
--split train（T010 加）：只导出训练视角的 renders/restored/depth 与 intrinsics.json，不测 FPS、不写介质参数。
"""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torchvision                                               # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup               # noqa: E402

from eval.efficiency import measure_fps, save_efficiency         # noqa: E402


def main():
    ap = ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps_repeats", type=int, default=5)
    ap.add_argument("--split", default="test", choices=["test", "train"],
                    help="T010 加：train 时只导出训练视角的深度与内参（供统一 TSDF），不测 FPS、不写介质参数")
    a = ap.parse_args()
    out = Path(a.out)
    for d in ["renders", "restored", "depth"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    cfg, pipeline, ckpt, step = eval_setup(Path(a.config), test_mode="test")
    model = pipeline.model.eval()
    ds = pipeline.datamanager.eval_dataset if a.split == "test" else pipeline.datamanager.train_dataset
    scale = float(ds._dataparser_outputs.dataparser_scale)
    names = [Path(p).stem for p in ds.image_filenames]
    cams = ds.cameras
    stats = {k: [] for k in ["medium_attn", "medium_bs", "medium_rgb"]}
    intr = {}
    with torch.no_grad():
        for i, name in enumerate(names):
            o = model.get_outputs_for_camera(cams[i:i + 1])
            torchvision.utils.save_image(o["rgb"].clamp(0, 1).permute(2, 0, 1), out / "renders" / f"{name}.png")
            torchvision.utils.save_image(o["rgb_clear_clamp"].permute(2, 0, 1), out / "restored" / f"{name}.png")
            np.save(out / "depth" / f"{name}.npy", (o["depth"][..., 0] / scale).cpu().numpy().astype(np.float32))
            for k in stats:
                stats[k].append(o[k].reshape(-1, 3).cpu())
            c = cams[i]
            intr[name] = {"width": int(c.width), "height": int(c.height), "fx": float(c.fx), "fy": float(c.fy),
                          "cx": float(c.cx), "cy": float(c.cy)}
        (out / "intrinsics.json").write_text(json.dumps(intr, indent=1))
        if a.split == "train":
            print(f"train: {len(names)} 张深度 -> {out}")
            return
        fps = measure_fps(lambda c: model.get_outputs_for_camera(c), [cams[i:i + 1] for i in range(len(names))],
                          warmup=10, repeats=a.fps_repeats)
    medium = {"method": "water_splatting", "step": int(step), "dataparser_scale": scale,
              "model": "c = c_obj·exp(-σ_attn·s) + c_med·(1-exp(-σ_bs·s))（逐方向，体渲染沿视线积分）；σ 单位：1/COLMAP 单位长度"}
    for k, v in stats.items():
        v = torch.cat(v)
        f = scale if k != "medium_rgb" else 1.0
        medium[k + "_mean_rgb"] = (v.mean(0) * f).tolist()
        medium[k + "_std_rgb"] = (v.std(0) * f).tolist()
    (out / "medium.json").write_text(json.dumps(medium, indent=2, ensure_ascii=False))
    save_efficiency(out, fps=fps, num_gaussians=int(model.num_points))
    print(f"{len(names)} 张 -> {out}；fps={fps:.1f}；num_gaussians={model.num_points}；scale={scale}")


if __name__ == "__main__":
    main()
