#!/usr/bin/env python3
"""T007：WaterSplatting / uwgs-a 模型的测试视角导出，两种评测方式。

    direct/  直接用数据给的测试位姿渲染
    ttpo/    测试视角位姿对齐后渲染：固定场景与介质，每个测试视角单独优化 6 自由度位姿增量
             （SO3xR3 参数化，与 nerfstudio CameraOptimizer 相同；Adam，lr 1e-3 指数衰减到 1e-5，500 步，
             损失 0.8·L1 + 0.2·(1−SSIM)；取过程中损失最小的位姿，含第 0 步的原位姿），再渲染。
             修正通过变换高斯实现以得到精确梯度（src/uwgs_ns/pose_adj.py）。所有方法用同一套设置。
每个子目录下：renders/<name>.png（带水渲染，clamp 到 [0,1]）、restored/<name>.png、depth/<name>.npy（期望深度，
已除以 dataparser 尺度）。ttpo/ 另有 test_pose_delta.json（每个视角的旋转、平移修正量）。
模型目录下另写：
    poses_train_init.txt / poses_train_opt.txt：训练视角优化前 / 后的位姿（world-to-camera，OpenCV 相机系，
        nerfstudio 归一化后的世界系；与参考比较时用 Sim(3) 对齐，世界系不同不影响）
    efficiency.json：fps、num_gaussians（eval.efficiency 格式，合并已有的 train_min 等）

在 uwgs-ws 环境、external/water-splatting 目录下运行：
    python /shares2/mingde/ip/scripts/dir_a/eval_ttpo.py --config <.../config.yml> --out <方法输出目录>
"""

import json
import shutil
import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from nerfstudio.cameras.lie_groups import exp_map_SO3xR3  # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from torchmetrics.image import StructuralSimilarityIndexMeasure  # noqa: E402

from eval.efficiency import measure_fps, save_efficiency  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from uwgs_ns.pose_adj import attach_mixin  # noqa: E402

FLIP = np.diag([1.0, -1.0, -1.0])  # OpenGL(nerfstudio) <-> OpenCV 相机轴


def c2w_to_w2c_cv(c2w34: np.ndarray) -> np.ndarray:
    c2w = np.eye(4)
    c2w[:3, :4] = c2w34
    c2w[:3, :3] = c2w[:3, :3] @ FLIP
    return np.linalg.inv(c2w)


def write_poses(path, names, c2ws):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 文件名 qw qx qy qz tx ty tz（world-to-camera，OpenCV 相机系，nerfstudio 归一化世界系）\n")
        for n, c in zip(names, c2ws):
            e = c2w_to_w2c_cv(c)
            qx, qy, qz, qw = Rotation.from_matrix(e[:3, :3]).as_quat()
            t = e[:3, 3]
            f.write(f"{n} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f}\n")


def render_delta(model, cam, delta):
    """修正形式与 CameraOptimizer.apply_to_camera 相同（旋转在世界系左乘，相机中心平移）；
    通过变换高斯实现，梯度精确（见 src/uwgs_ns/pose_adj.py）。"""
    return model.get_outputs_with_adj(cam, exp_map_SO3xR3(delta[None])[0])


def save_outputs(o, out, name, scale):
    torchvision.utils.save_image(o["rgb"].clamp(0, 1).permute(2, 0, 1), out / "renders" / f"{name}.png")
    torchvision.utils.save_image(o["rgb_clear_clamp"].permute(2, 0, 1), out / "restored" / f"{name}.png")
    np.save(out / "depth" / f"{name}.npy", (o["depth"][..., 0] / scale).detach().cpu().numpy().astype(np.float32))


def main():
    ap = ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--fps-repeats", type=int, default=3)
    ap.add_argument("--train-views", action="store_true",
                    help="T008 选超参用：只渲染训练视角（用优化后的训练位姿），写 train_views/{depth/*.npy, psnr.json}，不碰测试视角")
    a = ap.parse_args()
    out = Path(a.out)
    torch.manual_seed(0)
    cfg, pipeline, ckpt, step = eval_setup(Path(a.config), test_mode="test")
    model = attach_mixin(pipeline.model.eval())
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.device

    # 训练视角位姿（优化前 / 后）
    tds = pipeline.datamanager.train_dataset
    tnames = [Path(p).name for p in tds.image_filenames]
    init = tds.cameras.camera_to_worlds.cpu().numpy()
    write_poses(out / "poses_train_init.txt", tnames, init)
    if hasattr(model, "camera_optimizer") and model.config.camera_optimizer.mode != "off":
        with torch.no_grad():
            adj = model.camera_optimizer(torch.arange(len(tnames))).cpu()
        c2w = torch.from_numpy(init).float()
        opt = torch.cat([torch.bmm(adj[:, :3, :3], c2w[:, :3, :3]), c2w[:, :3, 3:] + adj[:, :3, 3:]], -1).numpy()
    else:
        opt = init
    write_poses(out / "poses_train_opt.txt", tnames, opt)

    if a.train_views:
        tv = out / "train_views"
        (tv / "depth").mkdir(parents=True, exist_ok=True)
        tscale = float(tds._dataparser_outputs.dataparser_scale)
        tcams = tds.cameras.to(dev)
        has_opt = hasattr(model, "camera_optimizer") and model.config.camera_optimizer.mode != "off"
        psnrs = {}
        with torch.no_grad():
            adjs = model.camera_optimizer(torch.arange(len(tnames))).to(dev) if has_opt else None
            for i, n in enumerate(tnames):
                cam = tcams[i : i + 1]
                o = model.get_outputs_with_adj(cam, adjs[i]) if has_opt else model.get_outputs(cam)
                gt = tds[i]["image"][..., :3].to(dev).float()
                mse = float(((o["rgb"].clamp(0, 1) - gt) ** 2).mean())
                psnrs[n] = -10 * np.log10(max(mse, 1e-12))
                np.save(tv / "depth" / f"{Path(n).stem}.npy", (o["depth"][..., 0] / tscale).cpu().numpy().astype(np.float32))
        (tv / "psnr.json").write_text(json.dumps({"mean": float(np.mean(list(psnrs.values()))), "views": psnrs}, indent=1))
        print("train views psnr", np.mean(list(psnrs.values())))
        return

    ds = pipeline.datamanager.eval_dataset
    scale = float(ds._dataparser_outputs.dataparser_scale)
    names = [Path(p).stem for p in ds.image_filenames]
    cams = ds.cameras.to(dev)
    for sub in ("direct", "ttpo"):
        for d in ("renders", "restored", "depth"):
            (out / sub / d).mkdir(parents=True, exist_ok=True)

    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
    deltas = {}
    gamma = (a.lr_final / a.lr) ** (1.0 / max(a.steps, 1))
    for i, name in enumerate(names):
        cam = cams[i : i + 1]
        with torch.no_grad():
            save_outputs(model.get_outputs(cam), out / "direct", name, scale)
        gt = ds[i]["image"][..., :3].to(dev).float()
        delta = torch.zeros(6, device=dev, requires_grad=True)
        optim = torch.optim.Adam([delta], lr=a.lr)
        sched = torch.optim.lr_scheduler.ExponentialLR(optim, gamma)
        first = last = None
        best, best_delta = float("inf"), torch.zeros(6, device=dev)
        for it in range(a.steps):
            o = render_delta(model, cam, delta)
            pred = o["rgb"]
            loss = 0.8 * (pred - gt).abs().mean() + 0.2 * (1 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
            if float(loss) < best:  # 记录损失最小的位姿（第 0 步即原位姿），保证不比原位姿差
                best, best_delta = float(loss), delta.detach().clone()
            optim.zero_grad()
            loss.backward()
            optim.step()
            sched.step()
            if first is None:
                first = float(loss)
            last = float(loss)
        with torch.no_grad():
            save_outputs(render_delta(model, cam, best_delta), out / "ttpo", name, scale)
            adj = exp_map_SO3xR3(best_delta[None])[0].cpu().numpy()
        deltas[name] = {
            "rot_deg": float(np.degrees(Rotation.from_matrix(adj[:3, :3]).magnitude())),
            "trans_ns": float(np.linalg.norm(adj[:3, 3])),
            "trans_colmap": float(np.linalg.norm(adj[:3, 3]) / scale),
            "loss_first": first,
            "loss_last": last,
            "loss_best": best,
        }
        print(name, deltas[name], flush=True)
    (out / "ttpo" / "test_pose_delta.json").write_text(json.dumps(
        {"steps": a.steps, "lr": a.lr, "lr_final": a.lr_final, "loss": "0.8*L1+0.2*(1-SSIM)", "views": deltas}, indent=1))

    with torch.no_grad():
        fps = measure_fps(lambda c: model.get_outputs_for_camera(c), [cams[i : i + 1] for i in range(len(names))],
                          warmup=10, repeats=a.fps_repeats)
    save_efficiency(out, fps=fps, num_gaussians=int(model.num_points))
    for sub in ("direct", "ttpo"):
        if (out / "efficiency.json").exists():
            shutil.copy(out / "efficiency.json", out / sub / "efficiency.json")
    print(f"{len(names)} 张；fps={fps:.1f}；num_gaussians={model.num_points}")


if __name__ == "__main__":
    main()
