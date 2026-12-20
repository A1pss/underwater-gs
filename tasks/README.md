# 任务总表

任务流转与状态含义见 [docs/collaboration.md](../docs/collaboration.md)。状态只用：待开始、进行中、受阻、待核对、完成。

## 第一批：环境、数据、基线、评测（工作计划第 4–9 步）

| 编号 | 任务 | 依赖 | 状态 | 报告 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [T001](T001-env.md) | 搭建服务器环境 | 无 | 完成 | [报告](../reports/T001.md) | SeaSplat 单独建了 uwgs-ss 环境 |
| [T002](T002-datasets.md) | 下载并整理数据集 | T001 | 完成 | [报告](../reports/T002.md) | 5 个数据集已整理；FLSea 4 个序列各 150 张 |
| [T003](T003-render-baselines.md) | 复现介质感知渲染基线（3DGS、WaterSplatting、SeaSplat） | T001、T002 | 完成 | [报告](../reports/T003.md) | 三种子均值：WaterSplatting、SeaSplat 除 Curasao 外均在论文 0.5 dB 内；Curasao 种子波动大，已接受；口径写进 metrics.md 第 6 节 |
| [T004](T004-feedforward.md) | 跑通前馈几何模型推理（Wat3R、Depth Anything 3、VGGT） | T001、T002 | 完成 | [报告](../reports/T004.md) | Wat3R 官方 FLSea 复现与论文差 < 0.0005；DA3 四个数据集都最好；6 NTU 以上三个模型和 COLMAP 一样失效，方向 A 主张需调整（见报告） |
| [T005](T005-surface-baselines.md) | 复现面片高斯基线（2DGS、PGSR） | T001、T002 | 待开始 | | |
| [T006](T006-eval.md) | 编写统一评测脚本 | T001 | 进行中 | [报告](../reports/T006.md) | 第一期（渲染与效率）已完成，与 3DGS 官方 PSNR/SSIM 差异 < 3e-6；第二期的位姿、深度指标已在 T004 中写成，TSDF 与网格指标待做 |

建议顺序：T001 → T002 → T006 的渲染指标部分 → T003 → T004 → T005 → T006 的位姿与几何部分。T003、T004、T005 互不依赖，可以交替进行，比如一个模型在训练时去准备另一个。

## 后续任务（尚未编写）

T006 完成后，Claude 会核对基线结果并编写：合成浊度与合成几何场景（工作计划第 11–12 步）、方向 A 实现（第 13–20 步）、方向 B 实现（第 21–27 步）。
