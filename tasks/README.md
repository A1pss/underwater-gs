# 任务总表

任务流转与状态含义见 [docs/collaboration.md](../docs/collaboration.md)。状态只用：待开始、进行中、受阻、待核对、完成。

## 第一批：环境、数据、基线、评测（工作计划第 4–9 步）

| 编号 | 任务 | 依赖 | 状态 | 报告 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [T001](T001-env.md) | 搭建服务器环境 | 无 | 完成 | [报告](../reports/T001.md) | SeaSplat 单独建了 uwgs-ss 环境 |
| [T002](T002-datasets.md) | 下载并整理数据集 | T001 | 完成 | [报告](../reports/T002.md) | 5 个数据集已整理；FLSea 4 个序列各 150 张 |
| [T003](T003-render-baselines.md) | 复现介质感知渲染基线（3DGS、WaterSplatting、SeaSplat） | T001、T002 | 完成 | [报告](../reports/T003.md) | 三种子均值：WaterSplatting、SeaSplat 除 Curasao 外均在论文 0.5 dB 内；Curasao 种子波动大，已接受；口径写进 metrics.md 第 6 节 |
| [T004](T004-feedforward.md) | 跑通前馈几何模型推理（Wat3R、Depth Anything 3、VGGT） | T001、T002 | 完成 | [报告](../reports/T004.md) | Wat3R 官方 FLSea 复现与论文差 < 0.0005；DA3 四个数据集都最好；6 NTU 以上三个模型和 COLMAP 一样失效，方向 A 主张需调整（见报告） |
| [T005](T005-surface-baselines.md) | 复现面片高斯基线（2DGS、PGSR） | T001、T002 | 完成 | [报告](../reports/T005.md) | DTU 6/6 在论文值 0.1 mm 内（PGSR scan105 超 0.005）；SeaThru 上 2DGS/PGSR 比 WaterSplatting 低 2~6 dB，水体被做成“穹顶”状伪表面 |
| [T006](T006-eval.md) | 编写统一评测脚本 | T001 | 完成 | [报告](../reports/T006.md) | 渲染、效率、位姿、深度、TSDF、网格指标全部完成，33 项测试通过；与 3DGS 官方 PSNR/SSIM 差 < 3e-6，与 DTU 官方 Chamfer 差 ≤ 1.1% |

建议顺序：T001 → T002 → T006 的渲染指标部分 → T003 → T004 → T005 → T006 的位姿与几何部分。T003、T004、T005 互不依赖，可以交替进行，比如一个模型在训练时去准备另一个。

## 第二批：方向 A（第 3 章）

主张（2026-12-20 定，见 reports/T004.md）：前馈初始化比 COLMAP 能多撑一段浊度，并且在 COLMAP 能用的范围内更快、更稳；主力模型 DA3，Wat3R 作对照；6 NTU 以上写成失效分析。

| 编号 | 任务 | 依赖 | 状态 | 报告 | 备注 |
| --- | --- | --- | --- | --- | --- |
| [T007](T007-ff-init-pose-opt.md) | 方向 A（一）：前馈初始化 + 位姿联合优化 | T003、T004 | 完成 | [报告](../reports/T007.md) | 浑水里提升来自 DA3 稠密点云（2 NTU +2.7 dB）；位姿联合优化只在稀疏视角（SeaThru）有用 |
| [T008](T008-medium-init-depth-prior.md) | 方向 A（二）：介质闭式初始化 + 置信度 × 透射率加权深度先验 | T007 | 完成 | [报告](../reports/T008.md) | 介质初始化在 6 NTU +3.7 dB；深度先验让 FLSea 深度 AbsRel 0.093→0.062~0.068，但 SOTRUE 清水渲染降 2~3 dB；置信度加权无益，透射率加权有用 |
| [T009](T009-dtu-water.md) | 合成水下 DTU（DTU-Water）：有几何真值的可控浊度数据 | T002、T006 | 完成 | [报告](../reports/T009.md) | 15 扫描 × 4 档；真值深度反投影误差 0.16~0.23 mm；红通道透射率 1.00/0.61/0.37/0.15；与 SOTRUE NTU 无法可靠对应 |
| [T010](T010-dtu-water-bench.md) | DTU-Water 基准：浊度升高时各方法的渲染与几何退化 | T003、T005、T006、T008、T009 | 完成 | [报告](../reports/T010.md) | 表面型方法 L0→L3 Chamfer 坏 2~3.7 倍，介质型几何一直差；PSNR 与 Chamfer 排序相关性 L0 0.60→L3 0.03；方向 B 要改进的是 L3 |
| [T011](T011-dir-b-uwpgsr.md) | 方向 B（一）：PGSR + 逐像素介质成像（UW-PGSR） | T005、T009、T010 | 完成 | [报告](../reports/T011.md) | 最终配置 B6（介质 + 透射率加权 DA3 先验 + 透明度稀疏）：SeaThru 水体假表面 0.52~0.94→0~0.06；DTU-Water L3 Chamfer −24%；几何收益主要来自先验，介质参数不可辨识 |
| [T012](T012-dir-b-real.md) | 方向 B（二）：真实水下数据（FLSea、SOTRUE）上的 UW-PGSR 评测与效率测量 | T007、T008、T011 | 完成 | [报告](../reports/T012.md) | FLSea 深度 AbsRel：PGSR 0.093、方向 A 最好 0.062、UW-PGSR 0.042；SOTRUE 清水/2 NTU 比 WaterSplatting 高 0.5~1.1 dB；B6 渲染 240 FPS、训练 22 分钟 |
| [T013](T013-e2e.md) | A+B 端到端：前馈位姿与初始化接 UW-PGSR，浊度逐级升高时的渲染与几何 | T007、T010、T011、T012 | 完成 | [报告](../reports/T013.md) | DTU-Water：DA3 原始位姿不够表面重建用（Chamfer 3.8~5.1 mm，COLMAP 0.7~2.3）；COLMAP 位姿下 UW-PGSR 渲染 +0.7 dB、几何无稳定收益；SOTRUE 2 NTU：COLMAP+PGSR 28.3、只换 UW-PGSR 33.5、只换 DA3 34.9、两者都换 33.0 |
| [T014](T014-medium-identifiability.md) | 介质参数可辨识与去水复原（有限尝试） | T009、T010、T011 | 完成 | [报告](../reports/T014.md) | 线性 RGB 介质、0 阶球谐都没让衰减系数稳定可辨识（只有 L1 复原变好 +3.6 dB，浑水档无收益）；固定真值介质时复原 +6~8 dB、几何几乎不变；写成局限 |

## 后续任务（尚未编写）

方向 B 遗留：介质参数不可辨识（复原图不可用）、PGSR 不受水影响的场景上介质略伤几何（见 reports/T011.md 最后一节），视 T012 结果决定是否单开任务。
