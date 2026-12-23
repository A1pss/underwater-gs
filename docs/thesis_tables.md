# 论文最终使用的表格与图（工作计划第 30 步）

- 维护：Claude。每张表、每张图都写明数据来源（`results/` 下的 CSV 或报告小节）和生成脚本，论文里的数字以这里列出的 CSV 为准。
- 最后更新：2026-12-23
- 约定：PSNR 单位 dB；Chamfer 单位 mm（DTU 官方口径）；深度 AbsRel 无单位；种子数大于 1 时写均值 ± 标准差。

## 总体结构

论文主线是“浑水里，渲染指标好不等于几何好；前馈深度先验 + 逐像素介质成像让表面型方法不再长假表面，位姿准确时浑水档几何也更准；从图像直接出发时，位姿精度成为新的瓶颈”。对应四组证据：

| 章节 | 回答的问题 | 主要证据 |
| --- | --- | --- |
| 第 3 章 数据与评测 | 怎样在水下同时评渲染和几何 | T009（DTU-Water）、T006（统一评测）、T002（SOTRUE 浊度档） |
| 第 4 章 方向 A：前馈初始化 | 前馈位姿与稠密点云能否代替 COLMAP，撑到多浑 | T004、T007、T008 |
| 第 5 章 方向 B：UW-PGSR | 表面型方法加介质成像与深度先验后，几何是否变准、假表面是否消失 | T010、T011、T012 |
| 第 6 章 完整系统 | A+B 串起来从图像到网格，比常规流程好多少、快多少 | T013、T012 效率 |

## 表

### 表 3-1 DTU-Water 浊度档

- 内容：4 档的系数 c、红通道物体区域平均透射率、整图对比度；真值深度反投影误差。
- 来源：`results/T009/levels.csv`，`reports/T009.md`“结果”一节。
- 关键数：红通道透射率 1.00 / 0.61 / 0.37 / 0.15；真值深度反投影误差 0.16~0.23 mm。

### 表 3-2 数据集一览

- 内容：SeaThru-NeRF（4 场景，真实水，无几何真值）、FLSea-VI（4 段，米制深度真值）、SOTRUE（浊度 0/2/6 NTU，真值位姿）、DTU-Water（5 扫描 × 4 档，网格真值）；每个数据集用来评什么。
- 来源：`docs/datasets.md`、T002、T009 报告。

### 表 4-1 前馈模型的位姿与深度（T004）

- 内容：VGGT、Wat3R、DA3 在 SeaThru-NeRF（对 COLMAP）、SOTRUE（对真值）上的 AUC@30、RRE，FLSea 单目深度 AbsRel。
- 来源：`results/T004/seathru_nerf_pose.csv`、`sotrue_pose.csv`、`flsea_depth.csv`。
- 用途：说明为什么选 DA3 作主力。

### 表 4-2 方向 A 主表：初始化来源 × 位姿优化（T007）

- 内容：SeaThru-NeRF 4 场景与 SOTRUE 0/2 NTU，COLMAP、DA3、DA3 + 位姿联合优化，3 种子；SOTRUE 加真值位姿参照。
- 来源：`results/T007/seathru_nerf.csv`、`results/T007/sotrue.csv`。
- 关键数：SOTRUE 2 NTU DA3 35.03 对 COLMAP 32.04 ± 2.01；SeaThru 平均 DA3 + 位姿优化 28.22 对 COLMAP 29.41。
- 配图：图 4-2。

### 表 4-3 方向 A 拆因素：位姿还是点云（T007 对照）

- 内容：真值位姿 + DA3 点云、DA3 点云下采样到真值点数、COLMAP 位姿 + DA3 点云。
- 来源：`results/T007/runs.csv`（对照组），`reports/T007.md` 结论 2。
- 关键数：提升来自稠密点云（真值位姿 + DA3 点云 33.44 / 34.97），下采样后降到 28.95 / 29.37。

### 表 4-4 方向 A 消融：介质初始化与加权深度先验（T008）

- 内容：A0~A6 在 SeaThru、FLSea、SOTRUE 0/2/6 NTU 上的 PSNR（测试视角位姿对齐后）与 FLSea 深度 AbsRel。
- 来源：`results/T008/ablation.csv`；λ 敏感性 `results/T008/lambda_search.csv`。
- 关键数：6 NTU 介质初始化 +3.65 dB；FLSea 深度 0.093 → 0.062（A4，透射率加权）。
- 配图：图 4-3（`reports/figs/T008_ablation.png`）。

### 表 5-1 DTU-Water 基准：浊度升高时各方法的退化（T010）

- 内容：3DGS、2DGS、PGSR、WaterSplatting、uwgs-a2、UW-PGSR（B6）在 L0~L3 的 PSNR 与 Chamfer（5 扫描均值）。
- 来源：`results/T010/summary.csv`。
- 关键数（L3 Chamfer）：3DGS 8.37、2DGS 2.67、PGSR 1.07、WaterSplatting 2.31、UW-PGSR B6 0.815、B4t 0.742。PSNR 与 Chamfer 排序的 Spearman 相关 L0 0.60 → L3 0.03。
- 配图：图 5-1（`reports/figs/T010_chamfer.png`、`T010_psnr.png`）。

### 表 5-2 UW-PGSR 消融（T011）

- 内容：B0~B7 在 scan24_L2 上 3 种子的 PSNR 与 Chamfer；B1、B4t、B6 在 5 扫描 × 4 档上的 Chamfer。
- 来源：`reports/T011.md` 两张表（数据在 `results/T010/runs.csv`、`seeds.csv`，方法名 `uwpgsr_<变体>`）。
- 关键数：scan24_L2 Chamfer PGSR 0.81 ± 0.07 → B4t 0.50 ± 0.06、B6 0.58 ± 0.02。

### 表 5-3 SeaThru-NeRF 上的水体假表面（T011）

- 内容：PGSR、B1、B0p、B5、B6 的近处假表面比例（全图 / 水体区域）与 PSNR。
- 来源：`results/T011/floaters.csv`。
- 关键数：水体区域假表面 PGSR 0.52~0.94 → B6 0~0.055。
- 配图：图 5-2（`reports/figs/T011_seathru.jpg`）。

### 表 5-4 真实数据上的 UW-PGSR（T012）

- 内容：FLSea 4 段深度 AbsRel（与方向 A 的 A4、A6 同表）；SOTRUE 0/2/6 NTU PSNR（与 WaterSplatting、uwgsa 同表）。
- 来源：`results/T012/depth.csv`、`results/T012/render.csv`。
- 关键数：FLSea 深度平均 PGSR 0.093、A4 0.062、UW-PGSR B6 0.042；SOTRUE B6 31.93 / 33.22，WaterSplatting 31.45 / 32.14。

### 表 6-1 完整流程：位姿来源 × 表面模型，DTU-Water（T013）

- 来源：`results/T013/dtu_level.csv`（逐场景见 `dtu_scene.csv`，位姿见 `poses.csv`）。5 个扫描均值，PSNR / Chamfer，一个种子：

  | 位姿 | 模型 | L0 | L1 | L2 | L3 |
  | --- | --- | --- | --- | --- | --- |
  | 真值 | PGSR | 29.85 / 0.53 | 31.49 / 0.59 | 31.98 / 0.61 | 32.95 / 1.07 |
  | 真值 | UW-PGSR | 30.23 / 0.53 | 32.19 / 0.55 | 33.03 / 0.59 | 34.65 / 0.82 |
  | COLMAP | PGSR | 29.78 / 0.78 | 31.66 / 0.78 | 32.46 / 0.76 | 33.92 / 2.14 |
  | COLMAP | UW-PGSR | 30.55 / 0.70 | 32.37 / 0.77 | 33.15 / 0.77 | 34.67 / 2.32 |
  | DA3 | PGSR | 22.88 / 4.00 | 26.30 / 4.56 | 28.34 / 4.79 | 30.68 / 5.01 |
  | DA3 | UW-PGSR | 23.52 / 3.83 | 27.05 / 4.33 | 29.12 / 4.83 | 31.59 / 5.13 |
  | DA3+BA | UW-PGSR | 30.46 / 0.78 | 32.23 / 3.19 | 32.00 / 2.74 | 33.91 / 3.15 |

- 必须一起写的说明：L1~L3 的 DA3+BA 均值被 BA 发散或没做 BA 的场景拉高（收敛的 12 个场景与 COLMAP 相当）；COLMAP 的 L3 均值被 scan63、105 掉帧拉高；COLMAP 位姿下 UW-PGSR 没有稳定的几何收益。
- 配图：图 6-1、图 6-2。

### 表 6-2 完整流程：SOTRUE 真实浑水（T013）

- 来源：`results/T013/sotrue.csv`、`results/T007/sotrue.csv`（方向 A 用 direct 列）；成表见 `reports/T013.md`。
- 关键数（2 NTU）：COLMAP+PGSR 28.32、COLMAP+UW-PGSR 33.54、DA3+PGSR 34.87、DA3+UW-PGSR 33.03。两个改进单独用都有效，但不叠加。

### 表 6-3 效率（T012 + T013，工作计划第 29 步）

- 训练与渲染（scan24_L2，每块卡只跑一个任务，确认卡上没有别人的进程；`results/T012/efficiency.csv`）：

  | 方法 | 训练（分钟） | 峰值显存（GB） | 渲染 FPS | 高斯数 |
  | --- | --- | --- | --- | --- |
  | 3DGS | 8.0 | 0.98 | 246 | 31.0 万 |
  | 2DGS | 10.4 | 0.48 | 244 | 14.5 万 |
  | PGSR | 25.0 | 1.85 | 536 | 17.3 万 |
  | WaterSplatting | 4.5 | 0.83 | 321 | 15.4 万 |
  | uwgs-a2（方向 A） | 4.6 | 0.83 | 391 | 15.8 万 |
  | UW-PGSR B6（方向 B） | 22.3 | 1.95 | 240 | 17.3 万 |

- 位姿与初始化（DTU-Water 20 个场景，49 或 64 张图；`results/T013/poses.csv`）：

  | 来源 | 耗时 | 设备 | 备注 |
  | --- | --- | --- | --- |
  | COLMAP（特征 + 全量匹配 + 增量建图） | 平均 49 秒（12~97 秒） | CPU 16 线程 | 7 个场景没有全部注册（L1 起出现，L3 最差：37/49、37/64） |
  | DA3 前馈推理 | 平均 8.6 秒（5.6~14 秒），另加载模型 17.7 秒 | GPU，峰值显存 13.3 GB | 全部注册；位姿精度不够表面重建用（表 6-1） |
  | DA3 + BA | 特征与匹配约 21 秒 + 三角化与 BA 平均 29 秒 + DA3 推理 | CPU + GPU | 与 COLMAP 时间相当；匹配少时发散 |

- 结论：位姿求解只占全流程的很小一部分（COLMAP 不到 1 分钟，训练 22~25 分钟），前馈模型省下的时间对端到端耗时没有实际意义（与 T007 在 WaterSplatting 上的结论一致）；DA3 的代价是 13 GB 显存，比训练本身（约 2 GB）高得多。UW-PGSR 比 PGSR 训练略快、显存多 0.1 GB，渲染 FPS 从 536 降到 240（介质项每帧多一次逐像素计算），仍满足实时。
- T013 各运行的训练时间是四卡共用、每卡最多 4 个任务时测的，只记录、不进论文。

### 表 6-4 局限：介质参数可辨识与去水复原（T014）

- 内容：B6、线性介质、线性 + 0 阶球谐、真值介质（上限）在 L1~L3 的复原 PSNR 与 σ 误差。
- 来源：`results/T014/summary.csv`，成表见 `reports/T014.md`。
- 关键数：复原 PSNR B6 17.8 / 14.8 / 12.9，真值介质 24.0 / 22.3 / 19.5。

## 图

| 图 | 内容 | 文件 | 状态 |
| --- | --- | --- | --- |
| 3-1 | DTU-Water 四档示例 | `reports/figs/T009_levels.jpg` | 已有 |
| 3-2 | SOTRUE 浊度档示例 | `reports/figs/T002_sotrue_turbidity.jpg` | 已有 |
| 4-1 | 前馈模型在 SOTRUE 上的位姿 AUC 随浊度 | `reports/figs/T004_sotrue_auc.png` | 已有 |
| 4-2 | 方向 A：SOTRUE / SeaThru PSNR | `reports/figs/T007_psnr.png` | 已有 |
| 4-3 | 方向 A 消融 | `reports/figs/T008_ablation.png` | 已有 |
| 5-1 | 浊度 × Chamfer / PSNR（核心图：渲染好不等于几何好） | `reports/figs/T010_chamfer.png`、`T010_psnr.png` | 已有 |
| 5-2 | SeaThru 渲染与深度对比（假表面） | `reports/figs/T011_seathru.jpg` | 已有 |
| 6-1 | 完整流程 Chamfer / PSNR 随浊度（真值位姿作参照） | `reports/figs/T013_chamfer.png`、`T013_psnr.png` | 已有 |
| 6-2 | DTU-Water L3 网格对比（scan24、37；真值位姿 / COLMAP / DA3） | `reports/figs/T013_mesh.jpg` | 已有 |
