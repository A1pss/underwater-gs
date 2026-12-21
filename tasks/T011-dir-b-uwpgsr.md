# T011 方向 B（一）：PGSR + 逐像素介质成像（UW-PGSR）

- 依赖：T005（PGSR）、T006、T009（DTU-Water）、T010（对照组）
- 对应工作计划：第 21–24 步（方向 B 的主干与第一轮消融）
- 产出：`src/uwgs_b/`（训练与导出代码）、`scripts/dir_b/`、`results/T011/*.csv`、`reports/T011.md`

## 背景

T005 看到：PGSR、2DGS 在水下把开阔水体做成“穹顶”状的假表面；T010 试跑里 PGSR 的 Chamfer 从 L0 的 0.43 mm 升到 L2 的 0.75 mm。WaterSplatting 渲染最好，但它的期望深度几何很差（scan24_L2 Chamfer 2.13 mm）。方向 B 要做的是：几何仍由 PGSR 的平面化高斯和几何约束负责，水体的颜色交给一个显式的介质成像项，让高斯不再需要“冒充”水。

## 方法

渲染时 PGSR 给出物体颜色 J（黑背景下的预乘颜色，已含不透明度）、累积不透明度 A、平面深度 D。观测图像按 Sea-thru 成像模型合成：

I = J · exp(−σ_a · D) + B∞ · (1 − A · exp(−σ_b · D))

- A = 1 时就是 J·T_a + B∞(1 − T_b)；A = 0（没有任何高斯，开阔水体）时 I = B∞，即“无穷远”的水。高斯不必在水体里出现。
- 介质参数：σ_a、σ_b（softplus）、B∞（sigmoid），每通道一个，全局共享（版本 G）；或者像 WaterSplatting 那样由视线方向的小 MLP 给出（版本 D，消融用）。
- 初值：B∞ 取训练图像最亮 / 最远区域的颜色太依赖场景，统一用 0.5 灰；σ 初值取 0.1 / 场景中值深度（相机到稀疏点的中值距离）。T008 的闭式拟合在 DTU-Water 上不可辨识（T010 发现），这里不用。
- 几何损失沿用 PGSR：单视图法向一致性、多视图几何一致性、多视图 NCC。NCC 在观测图像上算：介质在一个小块里近似是仿射变换（乘 T、加后向散射），NCC 对仿射不变，所以不需要先去水。消融里对比“在复原图 J / A 上算 NCC”。
- 从第 1 步起就渲染平面深度（PGSR 默认 7000 步后才算），因为介质项需要 D。

## 要做的事

1. `src/uwgs_b/`：以 PGSR 的 `train.py` 为蓝本（复制后修改，保留 PGSR 版权声明，不改 `external/PGSR`），加介质模块、成像公式、开关参数；导出脚本输出带水渲染 I、复原图 J/A、平面深度、介质参数。
2. 正确性检查：介质关闭（σ = 0、B∞ = 0 且不学习）时与 PGSR 在 scan24_L0 上结果一致（Chamfer 差 < 0.05 mm）。
3. 在 DTU-Water 的 scan24、scan105 的 L0–L3 上与 PGSR、WaterSplatting 对比；跑通后扩展到 T010 的 5 个扫描。
4. 消融（scan24、105 的 L2、L3）：B0 = PGSR；B1 = 介质 G；B2 = 介质 D；B3 = B1 + NCC 在复原图上；B4 = B1 + DA3 深度先验（置信度 × 透射率加权，λ 0.3）。
5. SeaThru-NeRF 四个场景：渲染指标、伪几何比例（T005 的度量），对比 T005 的 PGSR 和 T003 的 WaterSplatting。

## 验收标准

- 正确性检查通过。
- DTU-Water L2、L3 上 Chamfer 比 PGSR 低，渲染 PSNR 比 PGSR 高；报告给出与 WaterSplatting 的差距。
- SeaThru 上伪几何比例明显低于 PGSR。

## 注意事项

- 所有运行用真值位姿（DTU-Water）或 COLMAP 位姿（SeaThru），不做位姿优化。
- 跑实验前检查 GPU 占用；正在运行的脚本不要原地修改。
