# underwater-gs

水下高斯泼溅场景重建：硕士学位论文的代码与实验仓库。

本仓库同时是 **Claude**（负责思路、文献与论文）和 **pi-web**（运行在 RTX 4090 服务器上，负责代码与实验）之间的协作通道：Claude 在 `tasks/` 里写任务说明，pi-web 写代码、跑实验，把结果写进 `reports/` 和 `results/`。

## 研究内容

论文暂定题目：《基于前馈几何先验的水下场景几何保真高斯重建方法研究》。全文基于 3D 高斯泼溅（3DGS），只做静态场景。

| 部分 | 要解决的问题 | 做法 |
| --- | --- | --- |
| 方向 A（第 3 章） | 浑浊水体里 COLMAP 注册失败，拿不到位姿和初值 | 用水下适配的前馈几何模型（Wat3R / Depth Anything 3 / VGGT）替代 COLMAP；用先验深度闭式拟合后向散射参数，作为介质的物理初始化；按“前馈置信度 × 水体透射率”自适应加权几何先验；位姿联合微调 |
| 方向 B（第 4 章） | 渲染指标好看，但几何是错的（用半透明薄层冒充水体） | 以 PGSR 式平面化 3D 高斯为主干接入介质渲染；水体与物体解耦损失；先去水还原颜色、再做透射率加权的多视角几何一致性。2DGS 作为对比基线与工程退路 |
| 综合实验（第 4 章末节） | 浊度逐级升高时渲染与几何的变化 | 串联 A+B，同时报告渲染、位姿、几何指标 |
| 方向 C（展望） | 深海人工随动光源 | 只写进结论章的展望，不做实验 |

选题依据：[Gaussian Splatting Underwater: A Controlled Cross-Regime Study](https://arxiv.org/html/2608.25483)（2026-08）指出两点尚无人解决：浊度到 7 NTU 时 COLMAP 只能注册约 1% 的帧；PSNR 与几何精度常常此消彼长。

## 硬约束

- 算力：单卡 RTX 4090，24 GB 显存。前馈大模型只做推理或轻量微调，不从头训练。
- 数据：只用公开数据集和自行合成的数据。
- 时间：2027-03-15 交论文，次月答辩。基于成熟开源代码二次开发。

## 目录结构

```
underwater-gs/
├── AGENTS.md            # 给 pi-web 等代码代理的工作规则（必读）
├── CLAUDE.md            # 给 Claude 的入口，内容指向 AGENTS.md
├── README.md            # 本文件
├── docs/
│   ├── refs.bib         # Zotero + Better BibTeX 自动导出，不要手改
│   ├── papers/          # 每篇文献一份 markdown 笔记，文件名 = citekey
│   ├── collaboration.md # Claude 与 pi-web 的协作约定（任务流转、分支、汇报格式）
│   └── metrics.md       # 统一评价指标的定义（所有实验以此为准）
├── tasks/               # Claude 写的任务说明，tasks/README.md 是任务总表
├── reports/             # pi-web 写的任务报告，一个任务一份
├── envs/                # conda 环境文件、安装脚本、第三方代码版本锁定
├── scripts/             # 数据下载、预处理、合成浊度等脚本
├── eval/                # 统一评测代码
├── configs/             # 实验配置
├── src/                 # 本文方法的代码（方向 A、B）
├── results/             # 小体积的结果表（CSV / JSON），可以提交
├── external/            # 第三方基线代码（git 忽略，按 envs/baselines.yaml 克隆）
└── data/                # 数据集（git 忽略，指向服务器上的数据目录）
```

大文件（数据集、模型权重、训练输出、渲染图、网格）一律不进仓库，放在服务器的 `$UWGS_DATA` 与 `$UWGS_OUT` 目录下，详见 [AGENTS.md](AGENTS.md)。

## 怎么协作

1. Claude 在 `tasks/` 新建任务说明 `Txxx-简称.md`，并在 [tasks/README.md](tasks/README.md) 总表登记。
2. pi-web 在任务分支上完成任务，写 `reports/Txxx.md`，开 PR 合入 `main`。
3. Claude 读报告、核对结果，给出下一步任务或修改意见。

完整规则见 [docs/collaboration.md](docs/collaboration.md)。

## 文献管理

- `docs/refs.bib` 由 Zotero 的 Better BibTeX 插件自动导出到本仓库，citekey 格式为“作者 + 年份 + 短标题”，例如 `kerbl20233d`。
- `docs/papers/<citekey>.md` 是每篇文献的中文笔记，模板见 [docs/papers/README.md](docs/papers/README.md)。
- 代码注释、报告和论文引用文献时，统一使用 citekey。

## 当前进度

见 [tasks/README.md](tasks/README.md) 的任务总表。
