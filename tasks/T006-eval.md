# T006 编写统一评测脚本

- 依赖：T001
- 对应工作计划：第 9 步
- 产出：`eval/` 下的代码与测试、`eval/README.md` 使用说明、`reports/T006.md`

## 背景

论文里所有方法必须用同一套代码、同一套定义算指标，否则对比不成立。指标定义已经写在 [docs/metrics.md](../docs/metrics.md)，本任务把它实现出来。分两期：第一期先做渲染与效率指标，供 T003 使用；第二期做位姿与几何指标，供 T004、T005 以及之后的方向 A、B 使用。

## 要做的事

### 第一期：渲染与效率

1. `eval/render_metrics.py`：输入渲染图目录与真值图目录（按文件名配对），输出 PSNR、SSIM、LPIPS（VGG 与 AlexNet 两个骨干）。实现细节按 `docs/metrics.md` 第 1 节。
2. `eval/efficiency.py`：提供一个上下文管理器或装饰器，记录训练时间与峰值显存；提供一个函数测量渲染 FPS（预热 10 帧后计时）。对 nerfstudio 系方法（WaterSplatting）可以从日志或 checkpoint 中读取。
3. `eval/run_eval.py`：总入口，参数 `--task --dataset --scene --method --pred <输出目录> --gt <processed 场景目录>`，按需调用各模块，写出 `metrics.json`（格式见 `docs/metrics.md` 第 5 节）。
4. `eval/aggregate.py`：扫描 `$UWGS_OUT/<task>/`，把所有 `metrics.json` 汇总成 `results/<task>/<dataset>.csv`。

### 第二期：位姿与几何

5. `eval/pose_metrics.py`：读取两份 `poses.txt`，做 Umeyama Sim(3) 对齐，输出注册率、ATE RMSE、RRE、RTE、AUC@5/15/30。AUC 的计算方式与 VGGT 官方评测代码一致（可参考其实现）。
6. `eval/depth_metrics.py`：深度 AbsRel、δ<1.25、RMSE，支持“无对齐”与“中值尺度对齐”两种模式。
7. `eval/tsdf.py`：用 Open3D 的 `ScalableTSDFVolume`，把任意方法的渲染深度与位姿融合成网格。体素大小、截断距离、深度截断从配置文件读入，保存到 `configs/eval/tsdf_<dataset>.yaml`。
8. `eval/mesh_metrics.py`：在预测网格与真值网格（或点云）上均匀采样点，计算 Chamfer（准确度、完整度、平均）、F-score@τ、法向误差。对 DTU 支持官方的观察遮罩与裁剪，结果要能与 2DGS / PGSR 自带脚本对上（在 T005 中验证）。

### 测试

9. `eval/tests/`：为每个指标写最小单元测试，例如：完全相同的两张图 PSNR 为无穷（或设上限）、SSIM 为 1；同一轨迹施加随机 Sim(3) 变换后 ATE 接近 0；同一网格自比较 Chamfer 为 0。用 `pytest` 运行。

## 验收标准

- 第一期：T003 的结果全部由本脚本生成；对同一组渲染图，本脚本与 3DGS 官方 `metrics.py` 的 PSNR、SSIM 差异小于 0.01。
- 第二期：单元测试全部通过；位姿指标在 T004 中使用；网格指标在 T005 的 DTU 实验中与官方脚本差距在 5% 以内。
- `eval/README.md` 写明每个脚本的用法示例。

## 注意事项

- 只依赖 numpy、torch、scikit-image 或 torchmetrics、lpips、open3d、scipy 等常用包，能在 `uwgs-gs` 环境里运行。
- 图像统一转为 float32、值域 [0, 1] 再计算；带 alpha 通道的图先按数据集约定合成背景。
- 指标定义有任何不明确或你认为不合理的地方，写进报告的“需要 Claude 决定的问题”，不要自行改定义。
