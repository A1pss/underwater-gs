# T001 搭建服务器环境

- 依赖：无
- 对应工作计划：第 4 步
- 产出：`envs/` 下的环境文件与安装脚本、`envs/baselines.yaml`、`reports/T001.md`

## 背景

后续所有基线和本文方法都在 RTX 4090（24 GB，计算能力 8.9）上运行。各基线依赖的 Python、PyTorch、CUDA 版本不一致（见下表），硬塞进一个环境容易互相破坏，所以按代码库分组建多个 conda 环境。

## 要做的事

1. 记录服务器基本信息：操作系统版本、驱动版本、`nvidia-smi` 显示的 CUDA 版本、磁盘可用空间、是否能访问 GitHub、Hugging Face、Google Drive、PyPI（不能访问的写明，并给出可用的镜像或代理方案）。
2. 选定数据与输出目录，设置 `UWGS_DATA`、`UWGS_OUT` 两个环境变量（见 [AGENTS.md](../AGENTS.md)）。数据集加输出预计需要 300 GB 以上，优先放在大容量盘。
3. 把下表的第三方代码克隆到 `external/<名称>`，在 `envs/baselines.yaml` 记录仓库地址、commit hash、所用环境：

   | 名称 | 仓库 | 作者给的环境 | 建议环境 |
   | --- | --- | --- | --- |
   | gaussian-splatting | https://github.com/graphdeco-inria/gaussian-splatting | 见其 README | `uwgs-gs` |
   | seasplat | https://github.com/dxyang/seasplat | Python 3.10，torch 2.1.0 + cu121 | `uwgs-gs` |
   | water-splatting | https://github.com/water-splatting/water-splatting | Python 3.8，torch 2.1.2 + cu118，nerfstudio 1.1.4，tiny-cuda-nn | `uwgs-ws` |
   | 2d-gaussian-splatting | https://github.com/hbb1/2d-gaussian-splatting | 自带 `environment.yml` | `uwgs-gs` |
   | PGSR | https://github.com/zju3dv/PGSR | Python 3.8，torch + cu118 | `uwgs-gs` |
   | Wat3R | https://github.com/LSXI7/Wat3R | 自带 `environment.yaml` | `uwgs-ff` |
   | Depth-Anything-3 | https://github.com/ByteDance-Seed/Depth-Anything-3 | torch ≥ 2，xformers | `uwgs-ff` |
   | vggt | https://github.com/facebookresearch/vggt | 见其 README | `uwgs-ff` |
   | gsplat | https://github.com/nerfstudio-project/gsplat | pip 安装 | 后续本文方法使用，先不装 |

   注意 `--recursive` 克隆子模块（各 3DGS 系代码的光栅化器都在子模块里）。

4. 建三个环境，目标是“一个环境服务一组代码”：
   - `uwgs-gs`：原版 3DGS 系代码（3DGS、SeaSplat、2DGS、PGSR）。建议 Python 3.10、torch 2.1.x + cu121 或 cu118，四个代码库的光栅化子模块都装在这里（它们的包名不同，可以共存；若有冲突，拆出 `uwgs-pgsr` 等单独环境并在报告说明）。
   - `uwgs-ws`：WaterSplatting，按作者说明用 Python 3.8、torch 2.1.2 + cu118、nerfstudio 1.1.4。
   - `uwgs-ff`：前馈模型（Wat3R、DA3、VGGT）。以 Wat3R 的 `environment.yaml` 为基础，再装 DA3 和 VGGT；冲突时拆分。
5. 编译 CUDA 扩展前设置 `TORCH_CUDA_ARCH_LIST="8.9"`，并确认 `nvcc --version` 与 torch 的 CUDA 版本一致（可用 conda 安装对应的 `cuda-toolkit`）。
6. 每个环境做冒烟测试：`python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`，再 import 该环境里每个光栅化扩展或模型包。
7. 导出环境文件：`conda env export --no-builds > envs/<环境名>.yml`，并写一个 `envs/setup.sh`，能从零重建这三个环境（可以分段注释，不要求全自动）。
8. 下载前馈模型权重到 `$UWGS_DATA/weights/`（Wat3R：https://huggingface.co/lsxi77777/Wat3R ；DA3：先下 `DA3-GIANT-1.1`，见其 README 的模型表；VGGT：`facebook/VGGT-1B`）。权重不进仓库。

## 验收标准

- 三个环境都能 import 各自的全部依赖，`torch.cuda.is_available()` 为 True。
- `envs/baselines.yaml` 中每个第三方代码都有 commit hash。
- `reports/T001.md` 写明服务器信息、目录路径、各环境的 Python / torch / CUDA 版本、遇到的问题。

## 注意事项

- 不要修改 `external/` 下第三方代码的源文件来“修环境”。确实要改（例如兼容新版 torch 的一行修复），用补丁文件放在 `envs/patches/<名称>.patch`，并在报告里说明。
- DA3 的 GIANT 系列权重是 CC BY-NC 4.0 许可，只用于学术研究，可以使用。
- 原版 3DGS 的 SIBR 可视化工具不需要装。
