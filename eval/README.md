# eval：统一评测脚本

指标定义以 [docs/metrics.md](../docs/metrics.md) 为准。在 `uwgs-gs` 环境、仓库根目录下运行（以 `python -m eval.xxx` 方式调用）。

第一期：渲染指标、效率指标、总入口、汇总。第二期：位姿、深度、TSDF、网格。两期均已完成（见 reports/T006.md）。

## 目录约定

```
$UWGS_OUT/<task>/<dataset>/<scene>/<method>/
├── renders/            # 测试视角渲染图，文件名与真值图同名（扩展名可不同）
├── efficiency.json     # 由 eval.efficiency 写出：train_min / peak_mem_gb / fps / num_gaussians
├── metrics.json        # 由 eval.run_eval 写出
└── per_view_render.json
```

真值来自 `$UWGS_DATA/processed/<dataset>/<scene>/`：`images/` 与 `split.json` 的 `test` 列表。

## 1. 渲染指标 `render_metrics.py`

```bash
# 两个目录按文件名配对
python -m eval.render_metrics --renders <渲染图目录> --gt <真值图目录> --out per_view.json
# 3DGS 官方 render.py 的 00000.png 命名：按排序顺序配对
python -m eval.render_metrics --renders M/test/ours_30000/renders --gt M/test/ours_30000/gt --by-order
```

- PSNR：RGB 一起算 MSE，逐张算后取平均；两图完全相同时截断为 100 dB。
- SSIM：与 3DGS `utils/loss_utils.ssim` 一致（11×11 高斯窗、σ=1.5、零填充）。
- LPIPS：官方 `lpips` 包 v0.1，输入从 [0,1] 映射到 [-1,1]，输出 `lpips_vgg`、`lpips_alex`。
  **注意**：3DGS、SeaSplat 自带的 `lpipsPyTorch` 直接喂 [0,1]，数值系统性偏低，与本脚本不可直接比较（见 reports/T006.md）。
- 带 alpha 的图按 `--bg r,g,b`（默认黑）合成背景。
- 渲染图分辨率低于真值图时默认报错；确认下采样倍数后用 `--resize-gt bicubic`，用 PIL 双三次把真值缩到渲染分辨率（与 3DGS `-r N` 的读图方式一致，已验证数值完全相同）。

## 2. 效率指标 `efficiency.py`

```python
from eval.efficiency import track_training, measure_fps, save_efficiency, count_gaussians
with track_training() as eff:          # 墙钟时间 + torch.cuda.max_memory_allocated
    train_loop()
fps = measure_fps(lambda v: render(v), test_views, warmup=10, repeats=5)
save_efficiency(out_dir, **eff, fps=fps, num_gaussians=n)
```

不改第三方代码时，用启动器在同一进程里跑训练脚本：

```bash
cd external/gaussian-splatting
python -m eval.efficiency track --out $M -- train.py -s $SCENE -m $M --eval        # 需 PYTHONPATH=仓库根目录
python -m eval.efficiency track --out $M --module nerfstudio.scripts.train -- water-splatting --data ...
python -m eval.efficiency count $M/point_cloud/iteration_30000/point_cloud.ply --out $M   # 或 nerfstudio 的 step-*.ckpt
```

启动器记的时间包含数据加载和训练中途的评测，比纯优化时间略长。

3DGS 系模型可以直接用 `scripts/eval/render_3dgs.py`：按原文件名导出测试视角到 `<model>/renders/`，同时测 FPS、读高斯数量写入 `efficiency.json`：

```bash
cd external/gaussian-splatting
python /shares2/mingde/ip/scripts/eval/render_3dgs.py -m $M
```

## 3. 总入口 `run_eval.py`

```bash
python -m eval.run_eval --task T003 --dataset seathru_nerf --scene Curasao --method 3dgs \
    --pred $UWGS_OUT/T003/seathru_nerf/Curasao/3dgs \
    --gt   $UWGS_DATA/processed/seathru_nerf/Curasao \
    [--resize-gt bicubic] [--by-order] [--notes "改了什么"]
```

- 默认算 `render,efficiency`；效率字段读 `<pred>/efficiency.json`，没有 `num_gaussians` 时自动从最新的 `point_cloud.ply` 或 `step-*.ckpt` 读取；`--train-min --fps --peak-mem-gb --num-gaussians --init-min` 可手动覆盖。
- 没算的指标不写进 JSON（不写 0）。
- `eval_info.render` 记录测试张数、评测分辨率、真值分辨率、下采样倍数、配对方式。
- 已有 `metrics.json` 时合并更新。

## 4. 汇总 `aggregate.py`

```bash
python -m eval.aggregate --task T003 [--exclude 3dgs_check]   # -> results/T003/<dataset>.csv
```

## 5. 测试与交叉核对

```bash
python -m pytest eval/tests -q
python scripts/eval/crosscheck_3dgs.py -m <3DGS 模型目录>... --out results/T006/crosscheck_3dgs.json
```

## 6. 位姿指标 `pose_metrics.py`（T006 第二期，T004 中写成）

```bash
python -m eval.pose_metrics --pred <poses.txt> --ref <poses.txt 或 COLMAP sparse/0 目录> [--names a.png b.png ...]
```

- 两份位姿按文件名配对，格式 `文件名 qw qx qy qz tx ty tz`（world-to-camera）；参考可以直接给 COLMAP 的 `images.bin`/`images.txt` 所在目录。
- 输出 `reg_rate`、`ate_rmse`（Umeyama Sim(3) 对齐相机中心）、`ate_rel`（ATE / 参考轨迹尺度）、`rre_deg`、`rte_deg`、`auc5/15/30`、`sim3_scale`。帧对误差与 AUC 的写法与 VGGT / Wat3R 官方 `evaluate_pose.py` 一致。
- `--names` 给定时只在这些帧上评估（例如只推理了隔帧子集）。

## 7. 深度指标 `depth_metrics.py`（T006 第二期，T004 中写成）

```bash
python -m eval.depth_metrics --pred <depth 目录> --gt <depth_gt 目录> [--align median|none|median_per_image]
```

- 两个目录里的 `.npy` 按文件名（去扩展名）配对；预测双线性插值到真值分辨率；只在真值 > 0 且有限处计算。
- `median`（默认，docs/metrics.md 主口径）：每场景一个全局中值尺度；`median_per_image` 只作补充。

## 8. 统一 TSDF 融合 `tsdf.py`（T006 第二期，T005 中写成）

```bash
python -m eval.tsdf --depth <深度目录，<名字>.npy> --poses <poses.txt 或 COLMAP sparse 目录> \
    --intrinsics <K.json> --config configs/eval/tsdf_<dataset>.yaml --out mesh.ply [--rgb <彩色图目录>]
```

- 所有方法用同一份 `configs/eval/tsdf_<dataset>.yaml`（`voxel_size`、`sdf_trunc`、`depth_trunc`、`num_cluster`）；深度是相机系 z，与位姿同单位，0 或非有限值视为无效。
- 内参 JSON 可以是一份 `{"width","height","fx","fy","cx","cy"}`，也可以按文件名各给一份；深度分辨率不同时按比例缩放。
- 2DGS 模型可用 `scripts/baselines/export_2dgs_depth.py` 导出深度、位姿、内参（DTU 上要加 `--depth_ratio 1.0 --mask`）。
  核对：2DGS DTU scan24 用本脚本重融合，DTU Chamfer 0.511 mm，2DGS 自带 TSDF 网格 0.491 mm（差 4%）。

## 9. 网格指标 `mesh_metrics.py`（T006 第二期，T005 中写成）

```bash
# 通用：两份网格或点云，表面按面积均匀采样到间距 density 后比较
python -m eval.mesh_metrics --pred mesh.ply --gt gt.ply --density 0.01 [--tau 0.05] [--max-dist ...] --out m.json
# DTU 官方口径：掩膜裁剪（膨胀 24 像素）、毫米坐标、ObsMask 观测体素、地平面以上真值点、20 mm 截断
python -m eval.mesh_metrics --dtu --pred mesh.ply --scan-dir data/processed/dtu/scan24 [--gt-dir <官方真值目录>] --out m.json
```

- 输出 `chamfer_acc`、`chamfer_comp`、`chamfer`，给 `--tau` 时加 `precision`、`recall`、`fscore`，两边都有法向时加 `normal_err_deg`（0~90°，不分正反面）。
- 与官方 DTUeval-python 的差别：官方在三角形上规则采样并逐点半径去重（先随机打乱，结果不确定）；这里按面积随机采样（固定种子）+ 体素下采样，可复现。
  在 T005 的 5 个 DTU 网格上与 2DGS / PGSR 自带脚本相差 0.01%~1.1%（`results/T005/dtu.csv`）。
