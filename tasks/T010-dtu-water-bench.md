# T010 DTU-Water 基准：浊度升高时各方法的渲染与几何退化

- 依赖：T003（3DGS、WaterSplatting）、T005（2DGS、PGSR）、T006（全部指标）、T008（uwgs-a2）、T009（DTU-Water）
- 对应工作计划：第 11–12 步的实验部分；同时是方向 B（第 21–27 步）的对照组
- 产出：`scripts/bench/` 下的脚本、`results/T010/*.csv`、`reports/T010.md`、`reports/figs/T010_*.png`

## 背景

T005 在真实水下数据上只能看渲染和伪几何截图。T009 有了浊度可控、几何真值精确的 DTU-Water，可以定量回答两个问题：

1. 浊度从 L0 升到 L3，表面型方法（2DGS、PGSR）的 Chamfer 坏多少？介质型方法（WaterSplatting、uwgs-a2）的几何能保住多少？
2. 渲染指标好不等于几何好：同一档位上，各方法的 PSNR 排序与 Chamfer 排序是否一致？

第 1 条是方向 B 的动机，第 2 条是论文讨论部分的论据。

## 设置

- 场景：scan24、37、63、105、114（覆盖建筑、小物体、纹理弱的物体），每个 4 档（L0–L3），共 20 个场景。
- 划分：`split.json` 的 `i % 8 == 0` 为测试视角，其余训练。所有方法都只用训练视角，包括几何（和 DTU 官方协议不同，报告注明；L0 上额外跑一次全部视角的 2DGS / PGSR 作参照）。
- 相机：用 DTU 真值位姿（`sparse/0`），不跑 COLMAP，排除位姿误差。
- 分辨率：`-r 2`（777×581），与 T005 的 DTU 设置一致。
- 方法：3DGS、2DGS、PGSR（作者 DTU 设置）；WaterSplatting（T003 设置）；uwgs-a2（T008 推荐配置：介质初始化 + 透射率加权深度先验，λ = 0.3）。前馈深度先验用 DA3 在训练视角上推理（流程同 T008）。
- 种子：一个（DTU 几何的惯例）；L2 档的 scan24 上跑三个种子估计波动，写进报告。

## 要做的事

1. 跑通一个场景（scan24_L2）的全部五个方法，检查输出齐全。
2. 渲染指标：测试视角 PSNR / SSIM / LPIPS（带水图像，对比合成的带水真值）。
3. 深度指标：测试视角渲染深度对 `depth_gt`（只在真值像素上），AbsRel、δ<1.25，`--align none`（位姿是真值，尺度已知）。
4. 几何指标：每个方法的渲染深度在训练视角上用 `eval/tsdf.py` + `configs/eval/tsdf_dtu.yaml` 统一融合，再用 `eval/mesh_metrics.py --dtu` 算 Chamfer；2DGS、PGSR 同时报告自带网格的结果。融合前用物体掩膜去掉背景深度（DTU 惯例）。
5. 介质型方法另存复原图（去水），对比 `processed/dtu/` 的原始图像算 PSNR，作为“复原质量”的补充指标。
6. 汇总：每个方法 × 档位一行，5 个场景的均值；画 Chamfer–档位、PSNR–档位两张折线图。

## 验收标准

- 100 个运行全部完成，`results/T010/runs.csv`（逐运行）与 `results/T010/summary.csv`（方法 × 档位）齐全。
- L0 上 2DGS、PGSR 的 Chamfer 与 T005 空气中的结果差距在 0.15 mm 以内（训练视角少了 1/8、背景换色，略差是正常的）。
- 报告回答“背景”里的两个问题，并指出方向 B 最需要改进的档位。

## 注意事项

- 跑实验前按 AGENTS.md 检查 GPU 占用；用 `scripts/baselines/gpu_chain.py` 排队，有人占卡时不启动。
- 正在运行的脚本不要原地修改。
