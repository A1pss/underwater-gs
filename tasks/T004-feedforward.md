# T004 跑通前馈几何模型推理（Wat3R、Depth Anything 3、VGGT）

- 依赖：T001（`uwgs-ff` 环境与权重）、T002（SeaThru-NeRF、Water3D、SOTRUE、FLSea-VI 均已整理）
- 对应工作计划：第 7 步
- 产出：`scripts/feedforward/` 下的统一推理脚本、`results/T004/*.csv`、`reports/T004.md`

## 背景

方向 A 的核心是用前馈几何模型替代 COLMAP，为高斯重建提供位姿、稠密深度和置信度。本任务先把三个候选模型跑通，输出统一格式，并初步比较它们在水下数据上的位姿与深度质量，为方向 A 选主力模型。

| 模型 | 说明 | 权重 |
| --- | --- | --- |
| VGGT | 通用前馈几何模型，Wat3R 的基础 | `facebook/VGGT-1B` |
| Wat3R | 用 Mean Teacher 把 VGGT 适配到水下，Apache-2.0 | https://huggingface.co/lsxi77777/Wat3R |
| Depth Anything 3 | 多视角几何模型，水下评测中与 Wat3R 互有胜负 | 先用 `DA3-GIANT-1.1` |

## 要做的事

1. 写一个统一推理脚本 `scripts/feedforward/infer.py`，参数：`--model {vggt,wat3r,da3} --scene <processed 场景目录> --out <输出目录>`。对一个场景的全部图像推理，输出：

   ```
   <out>/
   ├── poses.txt          # 每行 文件名 qw qx qy qz tx ty tz（world-to-camera），格式与 poses_gt.txt 相同
   ├── intrinsics.json    # 每张图的 fx fy cx cy 与推理分辨率
   ├── depth/<name>.npy   # 稠密深度，float32，推理分辨率
   ├── conf/<name>.npy    # 逐像素置信度
   ├── points.ply         # 按置信度筛选后的点云（筛选阈值写进 meta.json）
   ├── colmap/sparse/0/   # 把位姿、内参、点云转成 COLMAP 格式，供 3DGS 系代码直接读取
   └── meta.json          # 模型、权重版本、推理分辨率、帧数、耗时、峰值显存
   ```

2. 显存处理：24 GB 放不下全部帧时，按模型官方建议分块推理，再对齐拼接（写明分块大小与对齐方法）；或者先均匀抽帧。两种做法都在报告里说明。
3. 在 SeaThru-NeRF 四个场景上跑三个模型。以数据集自带的 COLMAP 位姿为参考，用 T006 的位姿指标（Sim(3) 对齐后的 ATE、RRE、RTE、AUC@30）评估。
4. 做一个“前馈初始化 + 3DGS”的冒烟测试：取一个场景，用 Wat3R 输出的 `colmap/sparse/0` 替换原 COLMAP 结果，训练原版 3DGS，确认流程能跑通并记录 PSNR。这只是验证接口，不是正式实验。
5. 在 Water3D、SOTRUE、FLSea-VI 的 processed 场景上补跑三个模型；有深度真值的（Water3D 的 20 个 `cv_*`、FLSea 4 段）用深度指标评估，有位姿真值的（SOTRUE）用位姿指标评估。SOTRUE 六档都要跑，重点看 turbid2~5（COLMAP 在这几档全部失败），这是方向 A 的核心证据。
6. 复现核对：用 Wat3R 官方 `evaluation/evaluate_depth.py --mode mono --dataset flsea_vi` 在 FLSea 的 u_canyon、coral_table_loop **整条序列**上跑单目深度评测（官方代码就是这两条序列、全部帧、用原始未去畸变图像）。数据已在 `$UWGS_DATA/raw/flsea_vi/`，按官方 README 软链接到 `evaluation/datasets/FLSea_VI` 即可，不用另下。结果与 Wat3R 论文表格并列，写出差值。这一步用来确认我们的 Wat3R 推理流程没出错；不用 Water3D 做复现核对，因为它的 `video_*` 场景缺原始深度（T002 决定不下）。

## 验收标准

- 三个模型在 SeaThru-NeRF 四个场景上都输出了完整的统一格式结果。
- `results/T004/seathru_nerf_pose.csv` 给出 3 模型 × 4 场景的位姿指标。
- 冒烟测试跑通，报告中写明 PSNR 和遇到的接口问题（坐标系约定、内参缩放、深度尺度等）。

## 注意事项

- 前馈模型输出的位姿通常没有绝对尺度，坐标系约定也可能是 camera-to-world 或 OpenGL 方向。转换时务必核对，并在报告中写清楚各模型的原始约定和转换方法。
- 推理分辨率与原图不同时，内参要按比例缩放。
- 只做推理，不训练、不微调模型。
- **Wat3R 的训练数据里有 FLSea-VI**：`training/config/wat3r_training.yaml` 的 `RealVideoDataset` 读取 `flsea_vi` 目录下全部序列的图像（自监督视频训练，不用深度），可能包括 u_canyon、coral_table_loop。所以 Wat3R 在 FLSea 上的结果可能偏乐观，报告和论文里要注明；比较三个模型时以 SeaThru-NeRF、SOTRUE 为主。
