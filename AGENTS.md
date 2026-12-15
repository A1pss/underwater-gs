# 代码代理工作规则（pi-web 必读）

本文件写给在服务器上工作的代码代理（pi-web）。开始任何任务前先读完本文件、[README.md](README.md) 和 [docs/collaboration.md](docs/collaboration.md)。

## 你的角色

- 你负责：搭环境、下载与整理数据、复现基线、写代码、跑实验、写报告。
- Claude 负责：写任务说明、定算法方案、核对结果、写论文。
- 用户 Alps 负责：做取舍决定。
- 任务从 `tasks/` 读取。任务说明没写到、又会影响结论的地方，不要自己拍板，写进报告的“需要 Claude 决定的问题”一节。

## 语言

报告、提交信息、代码注释用中文；变量名、函数名、文件名用英文。

## 服务器路径约定

在 `~/.bashrc` 里设置这两个环境变量，所有脚本都通过它们找数据，不要在代码里写死绝对路径：

```bash
export UWGS_DATA=/path/to/uwgs_data     # 数据集根目录（原始数据 + 整理后数据）
export UWGS_OUT=/path/to/uwgs_outputs   # 训练输出、渲染图、网格、日志
```

实际路径由你根据服务器磁盘情况决定，写进 `reports/T001.md`。仓库里的 `data/` 可以是指向 `$UWGS_DATA` 的软链接。

数据目录结构：

```
$UWGS_DATA/
├── raw/<dataset>/                 # 原样下载的压缩包或文件，不改动
└── processed/<dataset>/<scene>/   # 整理后的统一格式（见 tasks/T002）
```

输出目录结构：

```
$UWGS_OUT/<task>/<dataset>/<scene>/<method>/
├── config.yaml / cmd.txt   # 完整命令与超参，保证可复现
├── renders/                # 测试视角渲染图
├── depth/                  # 渲染深度（.npy 或 16 位 png）
├── mesh/                   # 提取的网格（如有）
├── poses/                  # 估计的位姿（如有）
└── metrics.json            # 统一评测脚本的输出
```

## 什么可以提交，什么不可以

| 可以提交 | 不可以提交 |
| --- | --- |
| 代码、脚本、配置 | 数据集、模型权重、checkpoint |
| `envs/` 下的环境文件 | 渲染图、深度图、网格、视频 |
| `results/` 下的 CSV / JSON 汇总表（单个文件小于 1 MB） | 训练日志全文（只摘关键行进报告） |
| `reports/` 下的报告，以及少量用于说明问题的小图（`reports/figs/`，单张小于 500 KB） | 任何密钥、token、账号信息 |

第三方基线代码不要复制进仓库，克隆到 `external/`（已被 git 忽略），并在 `envs/baselines.yaml` 里记录仓库地址和 commit hash。

## 提交与推送

- 本项目不开分支、不走 PR：所有提交直接推送到 `main`。
- 提交信息以任务号开头，用中文写清楚做了什么，例如 `[T001] 添加 uwgs-gs 环境文件`。一个提交只做一件事。
- 推送前先 `git pull --rebase origin main`，避免覆盖 Claude 的提交。不要 force push，不要改写已推送的历史。

## 实验纪律

- 固定随机种子（默认 `seed=0`），在 `cmd.txt` 记录完整命令。
- 复现基线时先用作者默认超参。改了任何超参，在报告里写明改了什么、为什么改。
- 和论文报告的数值对不上时，如实写进报告，不要为了对齐去调测试集。
- 所有指标用 `eval/` 下的统一评测脚本计算，定义以 [docs/metrics.md](docs/metrics.md) 为准。基线自带的评测脚本只用来交叉核对。
- 训练前用 `nvidia-smi` 确认显存，记录每个实验的峰值显存和训练时间。

## 报告

每个任务完成（或卡住）时写 `reports/Txxx.md`，模板见 [docs/collaboration.md](docs/collaboration.md#任务报告模板)。卡住超过半天就先提交一份“进行中”的报告，写清卡在哪里、已经试过什么。
