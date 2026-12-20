# T007 方向 A（一）：前馈初始化 + 位姿联合优化

- 依赖：T003（WaterSplatting 基线与口径）、T004（DA3/Wat3R 推理结果、位姿与深度指标）
- 对应工作计划：方向 A（第 13–20 步）中的“前馈替代 COLMAP”与“位姿联合微调”
- 产出：`src/uwgs_ns/`（nerfstudio 插件，方法 `uwgs-a`）、`scripts/dir_a/`、`results/T007/*.csv`、`reports/T007.md`

## 背景

T004 的结论决定了方向 A 的主张（2026-12-20 定，见 reports/T004.md 末节）：

- 主张：**前馈初始化比 COLMAP 能多撑一段浊度，并且在 COLMAP 能用的范围内更快、更稳**。核心证据是 SOTRUE 2 NTU 档（DA3 位姿 AUC@30 0.895，COLMAP 0.389，注册率 98%），辅以 SeaThru-NeRF。6 NTU 以上前馈模型同样失效，写成失效分析。
- 主力前馈模型用 **DA3**（四个数据集位姿和深度都最好），Wat3R 作水下专用对照。
- 冒烟测试中，Wat3R 位姿初始化的 3DGS 测试 PSNR 比 COLMAP 版低 3.6 dB，训练视角却有 33.5 dB，原因是位姿误差（训练和测试视角都有）。所以训练时要联合优化相机位姿，评测时要先对齐测试视角位姿。

本任务把这条流水线在 WaterSplatting 主干上搭起来，并在 SeaThru-NeRF 和 SOTRUE 0~2 档上与 COLMAP 初始化对比。介质初始化与深度先验加权放在 T008。

## 要做的事

1. **主干与插件**：在 `src/uwgs_ns/` 写一个 nerfstudio 插件（`pip install -e` 装进 `uwgs-ws`），方法名 `uwgs-a`，继承 WaterSplatting 的模型与配置，不改 `external/` 里的代码。
   - 位姿优化：用 nerfstudio 自带的 `CameraOptimizerConfig(mode="SO3xR3")`，做法同 splatfacto：训练时 `camera_optimizer.apply_to_camera(camera)` 得到优化后的 c2w 再算 viewmat 和介质方向。WaterSplatting 的 `project_gaussians` 反向已经提供 viewmat 梯度（平移精确、旋转为近似），先用它；若位姿收敛差再考虑改进并写进报告。
   - 位姿学习率、正则沿用 splatfacto 默认（lr 1e-4 起，指数衰减），其他超参与 WaterSplatting 默认一致。
2. **数据视图**：为每个“场景 × 初始化”在 `$UWGS_OUT/T007/data/<dataset>/<scene>/<init>/` 建软链接视图（`images/` + `sparse/0/` + `train_list.txt`/`val_list.txt`/`test_list.txt`），`<init>` 取：
   - `colmap`：数据集自带 COLMAP（SeaThru-NeRF；SOTRUE 只有 turbid0、turbid1 有 SfM 结果 `sparse_sfm/0`）；
   - `gt`：SOTRUE 真值位姿 + 真值位姿三角化的点（`sparse/0`，点太少时随机初始化），作上界；
   - `da3`、`wat3r`：T004 的 `colmap/sparse/0`。
   - 测试集：SeaThru-NeRF 用 `split.json`；SOTRUE 用 T004 的隔帧 129 张子集，按文件名排序后 i % 8 == 0 为测试（在报告和 `docs/datasets.md` 写明）。
   - 分辨率：SeaThru-NeRF 同 T003（原分辨率）；SOTRUE 训练和评测都用 2 倍下采样（960×608），写进 `eval_info.render`。
3. **测试视角位姿对齐（评测协议）**：位姿是估计出来的，测试视角的位姿和训练出的场景不在同一个精确坐标系里。评测前固定场景和介质，对每个测试视角单独优化 6 自由度位姿增量（Adam，lr 1e-3 起，500 步，L1 + 0.2·D-SSIM，同 InstantSplat / CF-3DGS 的做法），再渲染评测。脚本 `scripts/dir_a/eval_ttpo.py`。
   - **所有方法（含 COLMAP、真值位姿）都同时报两种结果**：直接渲染、位姿对齐后渲染。主表用对齐后的结果，保证公平；报告里同时给直接渲染的结果。
4. **实验**（每组 3 个种子，按 docs/metrics.md 第 6 节）：

   | 数据 | 场景 | 方法 |
   | --- | --- | --- |
   | SeaThru-NeRF | 4 个 | `ws_colmap`（即 T003，可直接复用 3 种子结果再补位姿对齐评测）、`ws_da3`（不优化位姿）、`uwgs-a_da3`（优化位姿）、`uwgs-a_wat3r` |
   | SOTRUE | turbid0、1、2 | `ws_colmap`（turbid0、1）、`ws_gt`、`ws_da3`、`uwgs-a_da3`、`uwgs-a_gt`（真值位姿也打开位姿优化，检验优化不会把好位姿拉坏） |
   | SOTRUE | turbid3 | `uwgs-a_da3` 一组 1 个种子，作失效分析 |

5. **指标**：
   - 渲染：PSNR、SSIM、LPIPS（统一脚本，两种评测方式）。
   - 位姿：训练结束后的训练视角位姿与参考比较（SOTRUE 用真值，SeaThru-NeRF 用 COLMAP），用 `eval/pose_metrics.py`，并与优化前（DA3 原始输出）对比，看联合优化是否改善了位姿。
   - 效率：`init_min`（前馈推理时间，取 T004 `meta.json`；COLMAP 为 SfM 时间）、`train_min`、`fps`、`peak_mem_gb`。COLMAP 的时间需要重新测：用 T002 同样的 pycolmap 流程（同参数、同线程数）在这些场景上重跑 SfM 并计时，写进 `results/T007/colmap_time.csv`。
6. 汇总到 `results/T007/seathru_nerf.csv`、`results/T007/sotrue.csv`（三种子均值 ± 标准差），以及 `results/T007/pose_after_opt.csv`。

## 验收标准

- `uwgs-a` 插件能用 `ns-train uwgs-a ...` 训练，位姿优化打开/关闭由配置控制，关闭时与 WaterSplatting 结果在种子波动范围内一致（在 SeaThru-NeRF 一个场景上验证）。
- 位姿对齐评测脚本在 COLMAP 基线上不降低指标（对齐后 PSNR ≥ 直接渲染 − 0.05 dB）。
- 上表全部组合跑完，结果表完整；报告回答三个问题：(1) SeaThru-NeRF 上 DA3 初始化 + 位姿优化与 COLMAP 的差距；(2) SOTRUE 2 NTU 上前馈初始化与 COLMAP、真值位姿的差距；(3) 联合优化后位姿精度是否提升。

## 注意事项

- 不要为了让前馈方法好看而调测试集或挑视角；位姿对齐对所有方法用同一套步数和学习率。
- 用显卡前用 `nvidia-smi` 确认没有别人的进程；有人占用就停下来告诉用户。
- 没有新的大体积下载（SOTRUE trial2 暂不需要）。
- nerfstudio 的 colmap 解析器按 image_id 排序划分，必须用 list 文件对齐划分（见 T003 报告）。
- 前馈点云 30 万点、COLMAP 稀疏点数万：初始点数不同会影响训练，报告里写明；必要时加一组把前馈点云下采样到与 COLMAP 相同点数的对照。
