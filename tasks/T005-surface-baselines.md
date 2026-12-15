# T005 复现面片高斯基线（2DGS、PGSR）

- 依赖：T001、T002（DTU 部分，SeaThru-NeRF）；几何评测用 T006
- 对应工作计划：第 8 步
- 产出：`scripts/baselines/` 下的脚本、`results/T005/*.csv`、`reports/T005.md`

## 背景

方向 B 以 PGSR（平面化 3D 高斯）为主干接入介质渲染，2DGS 作为对比基线和工程退路。本任务先在空气中的 DTU 上确认两者能复现论文的几何精度，同时验证我们的网格评测流程是对的；再把它们直接用到水下场景，观察几何会坏成什么样，这正是方向 B 要解决的问题。

## 要做的事

1. 在 DTU 的 scan24、scan37、scan105 上，按作者默认设置训练 2DGS 和 PGSR，提取网格（2DGS 用其 TSDF 网格提取；PGSR 用其自带脚本）。
2. 用各自仓库自带的 DTU 评测脚本计算 Chamfer 距离，与论文逐扫描数值对比。注意 PGSR README 说明 2024-07 调整超参后 DTU 平均 Chamfer 降到 0.47，与论文表格不同，以 README 的新数值为准并注明。
3. 用 T006 的统一几何评测再算一次，与自带脚本结果比较，差异写进报告。这一步是在检验 T006 的网格指标是否实现正确。
4. 在 SeaThru-NeRF 四个场景上，直接训练 2DGS 和 PGSR（不加任何介质建模），导出：测试视角渲染图、渲染深度、法向图、提取的网格。计算渲染指标。
5. 对 SeaThru-NeRF 的一个场景，把 3DGS（来自 T003）、2DGS、PGSR、WaterSplatting（来自 T003）的网格或深度放在一起截图，观察水体区域是否出现“雾状薄片”等伪几何，放进 `reports/figs/T005_floaters.jpg`，并用两三句话描述看到的现象。

## 验收标准

- DTU 三个扫描上，两个方法的 Chamfer 与论文（或 README 更新值）差距在 0.1 mm 以内；超出的说明原因。
- 统一几何评测与自带脚本的 Chamfer 差距在 5% 以内，或说明差异来源（采样密度、裁剪、遮罩等）。
- `results/T005/dtu.csv`、`results/T005/seathru_nerf.csv` 完整。
- 报告附有第 5 步的对比图和现象描述。

## 注意事项

- 2DGS 预处理版 DTU 把遮罩存在 alpha 通道，按其 README 说明处理背景；DTU 上保持作者默认的遮罩设置，以便对齐论文数值。
- PGSR 编译的是 `diff-plane-rasterization`，2DGS 是 `diff-surfel-rasterization`，两者与原版 3DGS 的光栅化包名不同，可以装在同一环境。若冲突，在 T001 报告中补充说明。
- SeaThru-NeRF 上没有几何真值，第 4 步只看渲染指标和可视化，不算几何指标。
