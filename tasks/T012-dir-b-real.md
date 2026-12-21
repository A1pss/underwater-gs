# T012 方向 B（二）：真实水下数据上的 UW-PGSR 评测与效率测量

- 依赖：T007、T008（同一批视图与方向 A 的结果）、T011（UW-PGSR 最终配置 B6）
- 对应工作计划：第 25–27 步（方向 B 在真实数据上的验证、与方向 A 的对比、效率）
- 产出：`scripts/dir_b/run_t012.sh`、`scripts/dir_b/summarize_t012.py`、`results/T012/*.csv`、`reports/T012.md`

## 背景

T011 在 DTU-Water（合成水、几何真值）和 SeaThru-NeRF（真实水、无几何真值）上评了 UW-PGSR。还缺两类证据：

1. 真实水下、**有深度真值**的数据：FLSea-VI 的 4 段序列有米制深度真值（T008 用它评方向 A 的深度）。
2. 真实水下、**浊度可控**的数据：SOTRUE 的 turbid0（清水）、turbid1（约 2 NTU）、turbid2（约 6 NTU）。

另外 T010、T011 的训练时间都是多任务共卡测的，不能进论文。论文的效率表需要串行、独占一块卡重测。

## 设置

- 视图与划分完全沿用 T007/T008，便于和方向 A 直接对比：
  - FLSea-VI：`$UWGS_OUT/T007/data/flsea_vi/<scene>/da3`（DA3 位姿，原分辨率），测试视角 `i % 8 == 0`。深度按 T008 的口径评：测试视角渲染深度对 `depth_gt`，每个场景一个全局中值尺度（`eval/depth_metrics.py`，`align="median"`）。
  - SOTRUE：`$UWGS_OUT/T007/data/sotrue/<scene>/gt`（真值位姿、隔帧 258 张、2 倍下采样），场景 turbid0、turbid1、turbid2（trial1）。turbid2 上 DA3 位姿已失效（Sim(3) 对齐的相机中心残差为轨迹尺度的 78%，turbid0、turbid1 为 3–4%），先验尺度不可信，所以 turbid2 只跑 PGSR 和 B5（B6 去掉先验），作失效分析。
- 方法：PGSR（作者 DTU 设置，与 T005 相同）、UW-PGSR B6（最终配置）、B0p（只加先验，对照）。方向 A 的 uwgsa（WaterSplatting + DA3 初始化）、A 最终配置直接取 T007/T008 的“直接渲染”结果（不用测试时位姿优化的数字，因为 PGSR 系列没有位姿优化）。
- DA3 先验：FLSea 用视图里已有的 `prior/`（T004 输出，和 DA3 位姿同尺度）；SOTRUE 用 `scripts/bench/prior_t010.py --dataset sotrue`，Sim(3) 对齐到真值位姿。
- 种子：一个；B6 在 FLSea u_canyon 和 SOTRUE turbid1 上加种子 1、2。

## 要做的事

1. `prior_t010.py` 支持 `--dataset sotrue`（视图路径按上面），SOTRUE 生成先验；FLSea 直接用视图里已有的先验。
2. `run_t012.sh`：训练、导出（`src/uwgs_b/export_b.py`）、渲染指标（`eval.run_eval`），FLSea 另算深度指标。
3. 汇总：`results/T012/render.csv`（场景 × 方法的 PSNR / SSIM / LPIPS）、`results/T012/depth.csv`（FLSea 深度 AbsRel、δ<1.25），和方向 A 的对应数字放在同一张表。
4. 效率：在 scan24_L2 和 IUI3 上，3DGS、2DGS、PGSR、WaterSplatting、uwgs-a2、UW-PGSR B6 各跑一次，**每块卡只跑一个任务、确认卡上没有别人的进程**，记录训练时间、峰值显存、高斯数、渲染 FPS（测试视角）。
5. 报告：真实数据上 B6 相对 PGSR、WaterSplatting、方向 A 的位置；FLSea 深度是否比方向 A 更准；SOTRUE 上随浊度的变化。

## 验收标准

- FLSea 4 段、SOTRUE 3 档的三个方法全部完成，汇总表齐全。
- FLSea 深度：报告 B6 与 PGSR、方向 A 最好配置（T008 的 A4，深度 AbsRel 0.062）的差距，不预设结论。
- 效率表的每个数字都是独占一块卡测的，报告里写明卡号、同卡有无其他进程。

## 注意事项

- 跑实验前按 AGENTS.md 检查 GPU 占用，用 `scripts/baselines/gpu_chain.py` 排队；效率测量用 `--also-busy-if-own`（每卡一个任务）。
- 正在运行的脚本不要原地修改。
