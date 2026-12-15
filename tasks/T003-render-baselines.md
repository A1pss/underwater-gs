# T003 复现介质感知渲染基线（3DGS、WaterSplatting、SeaSplat）

- 依赖：T001、T002（SeaThru-NeRF 部分）；评测用 T006 的渲染指标部分
- 对应工作计划：第 6 步
- 产出：`scripts/baselines/` 下的训练与渲染脚本、`results/T003/seathru_nerf.csv`、`reports/T003.md`

## 背景

这三个方法是论文第 3、4 章所有对比表的基础。3DGS 不建模水体；WaterSplatting 用体渲染建模介质，是方向 A 的代码主干；SeaSplat 在 3DGS 上加了物理成像模型。先确认它们在 SeaThru-NeRF 上能复现论文数值，后面的对比才可信。

## 要做的事

1. 在 SeaThru-NeRF 四个场景（去畸变版）上分别训练三个方法，全部使用数据集提供的 COLMAP 位姿和作者默认超参，`seed=0`。
   - 3DGS：`external/gaussian-splatting`，默认 30k 迭代。
   - WaterSplatting：按其 README 用 `ns-train water-splatting ... colmap ...`；注意它的训练 / 测试划分要与 `split.json` 一致（nerfstudio 默认划分不同，必要时改数据解析参数或写一个划分文件）。
   - SeaSplat：`external/seasplat`，按其 README。
2. 对每个“场景 × 方法”，在测试视角导出：
   - 渲染图（带水体的完整渲染）→ `renders/`
   - 渲染深度 → `depth/`（后续方向 B 和几何对比要用）
   - WaterSplatting 与 SeaSplat 额外导出去水后的复原图 → `restored/`，以及学到的介质参数（衰减、后向散射系数）→ `medium.json`
3. 用 T006 的统一评测脚本计算 PSNR、SSIM、LPIPS 和效率指标，写入各自的 `metrics.json`，汇总到 `results/T003/seathru_nerf.csv`。
4. 把三篇论文在 SeaThru-NeRF 上报告的逐场景数值抄进报告，与复现值并列，写出差值。论文中没有的组合（例如原论文未报告 3DGS）注明“论文未报告”。
5. 每个方法再用其自带的评测脚本算一次 PSNR，与统一脚本对比。若差异大于 0.1 dB，找出原因（划分、分辨率、值域、背景处理等）并写进报告。

## 验收标准

- 12 个“场景 × 方法”组合全部跑完，`results/T003/seathru_nerf.csv` 完整。
- WaterSplatting 与 SeaSplat 的逐场景 PSNR 与各自论文差距在 0.5 dB 以内；超出的，报告中给出已排查的原因。
- 报告包含每个方法的训练时间、渲染 FPS、峰值显存。
- 每个场景挑一个测试视角，把三个方法的渲染图、深度图拼成一张对比小图放进 `reports/figs/T003_<scene>.jpg`（单张小于 500 KB）。

## 注意事项

- 不要为了对齐论文数值去改测试集或挑视角。对不上就如实报告。
- WaterSplatting 依赖 nerfstudio 的 wandb 可视化，服务器上可以用 `--vis tensorboard` 或关闭可视化。
- 渲染深度的定义（期望深度还是中值深度）在报告中写明，各方法尽量统一为期望深度。
