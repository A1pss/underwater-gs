# 论文最终使用的表格与图（工作计划第 30 步）

- 维护：Claude。每张表、每张图都写明数据来源（`results/` 下的 CSV 或报告小节）和生成脚本，论文里的数字以这里列出的 CSV 为准。
- 最后更新：2026-12-22（T013 结果待补，标“待 T013”的位置跑完后填）
- 约定：PSNR 单位 dB；Chamfer 单位 mm（DTU 官方口径）；深度 AbsRel 无单位；种子数大于 1 时写均值 ± 标准差。

## 总体结构

论文主线是“浑水里，渲染指标好不等于几何好；前馈几何先验 + 逐像素介质成像让表面型方法在浑水里既不长假表面、几何也更准”。对应四组证据：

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

### 表 6-1 完整流程：位姿来源 × 表面模型（T013，待 T013）

- 内容：DTU-Water L0~L3 上 COLMAP+PGSR、COLMAP+UW-PGSR、DA3+PGSR、DA3+UW-PGSR 的 PSNR、Chamfer、位姿 ATE；真值位姿的 PGSR 与 UW-PGSR 作上限参照；分“DA3 位姿准”（scan24/37/63）和“DA3 位姿差”（scan105/114）两组。
- 来源：`results/T013/dtu_level.csv`、`dtu_scene.csv`、`poses.csv`。

### 表 6-2 SOTRUE 上的完整流程（T013，待 T013）

- 内容：清水、2 NTU，四个组合 3 种子 PSNR；与方向 A（T007 DA3 + WaterSplatting）并列。
- 来源：`results/T013/sotrue.csv`、`results/T007/sotrue.csv`。

### 表 6-3 效率（T012 + T013）

- 内容：scan24_L2 上各方法独占一块卡的训练时间、峰值显存、渲染 FPS、高斯数（T012）；加一列“位姿求解”：COLMAP（CPU 16 线程）与 DA3（GPU 推理，另列模型加载与峰值显存）。
- 来源：`results/T012/efficiency.csv`；位姿时间 `results/T013/poses.csv`（待 T013）。
- 关键数：PGSR 25.0 分钟 / 1.85 GB / 536 FPS；UW-PGSR B6 22.3 分钟 / 1.95 GB / 240 FPS；WaterSplatting 4.5 分钟 / 0.83 GB / 321 FPS。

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
| 6-1 | 完整流程 Chamfer 随浊度（四组合 + 真值位姿参照） | 待 T013 | 待做 |
| 6-2 | DTU-Water L3 网格对比（PGSR、WaterSplatting、COLMAP+PGSR、DA3+UW-PGSR） | 待 T013 | 待做 |
