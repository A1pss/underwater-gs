# Claude 与 pi-web 的协作约定

三方分工：**Claude** 写任务和方案、核对结果、写论文；**pi-web** 在服务器上写代码和跑实验；**Alps** 做取舍决定。双方只通过本仓库交换信息，不依赖聊天记录。

## 任务流转

```
Claude 写 tasks/Txxx-简称.md，总表登记为「待开始」
        │
        ▼
pi-web 开始任务，总表改为「进行中」
        │
        ▼
pi-web 写代码、跑实验，写 reports/Txxx.md
        │
        ├── 卡住 → 报告状态写「受阻」，列出问题 → Claude 回复（见下文“提问与回复”）
        │
        ▼
pi-web 推送到 main，总表改为「待核对」
        │
        ▼
Claude 核对报告与结果 → 通过：总表改为「完成」
                       → 不通过：在报告末尾写修改意见，回到 pi-web
```

## 任务状态

`tasks/README.md` 总表里的状态只用这五个值：待开始、进行中、受阻、待核对、完成。

谁改状态：pi-web 改“进行中”“受阻”“待核对”；Claude 改“待开始”“完成”。

## 任务编号与依赖

- 任务编号按创建顺序递增：T001、T002……，不重复使用。
- 一个任务改动较大时，Claude 新开任务（例如 T003 的后续是 T010），不改写已完成任务的说明。
- 每个任务说明的开头写明“依赖”。依赖的任务没完成时，可以先做不受影响的部分。

## 任务说明模板（Claude 写）

```markdown
# Txxx 任务标题

- 依赖：Tyyy
- 对应工作计划：第 n 步
- 产出：代码 / 数据 / 报告 / 结果表

## 背景
为什么做这件事，和论文哪一章有关。

## 要做的事
1. ……
2. ……

## 验收标准
可检查的条件，例如“SeaThru-NeRF 四个场景 PSNR 与论文差距不超过 0.5 dB”。

## 注意事项
已知的坑、不要做的事。
```

## 任务报告模板

pi-web 写在 `reports/Txxx.md`：

```markdown
# Txxx 报告：任务标题

- 状态：进行中 / 受阻 / 待核对
- 相关提交：commit hash 列表
- 最后更新：YYYY-MM-DD

## 结论
三五句话：做成了什么，没做成什么。

## 环境
conda 环境名、关键依赖版本、GPU、CUDA 版本。

## 做了什么
按步骤列出，附关键命令（完整命令在 $UWGS_OUT/.../cmd.txt）。

## 结果
表格。数值来自 eval/ 统一评测脚本；与论文报告值并列，写出差值。

## 问题与偏差
和任务说明或论文不一致的地方、改过的超参、失败的尝试。

## 需要 Claude 决定的问题
编号列出。没有就写“无”。
```

## 提问与回复

- pi-web 在报告的“需要 Claude 决定的问题”里提问，并把总表状态改为“受阻”或“待核对”。
- Claude 的回复写在同一份报告末尾的“Claude 回复”一节，按问题编号逐条回答；需要改任务时直接修改任务说明并在总表备注。
- 紧急或需要用户决定的事，由 Claude 转告 Alps。

## 提交规则

Claude 和 pi-web 都直接在 `main` 上提交和推送，不开分支、不走 PR。

- 提交信息以任务号开头，例如 `[T003] 添加 WaterSplatting 训练脚本`；Claude 的文档类提交用 `[docs]`。
- 推送前先 `git pull --rebase origin main`。遇到冲突时只解决自己改动的部分，拿不准就在报告里说明。
- 不要 force push，不要改写已推送的历史。
- 双方改动的目录基本不重叠：Claude 主要改 `tasks/`、`docs/`、报告末尾的“Claude 回复”；pi-web 改代码、`envs/`、`results/`、`reports/`。

## 结果文件约定

- 单次实验的指标：`$UWGS_OUT/<task>/<dataset>/<scene>/<method>/metrics.json`（不提交）。
- 汇总表：`results/<task>/<dataset>.csv`（提交）。每行一个“场景 × 方法”，列名与 [metrics.md](metrics.md) 中的字段名一致。
- 论文用表由 Claude 从 `results/` 汇总生成，pi-web 不需要排版。

## 文献

- 引用文献时一律用 `docs/refs.bib` 中的 citekey。
- pi-web 需要理解某篇论文时，先看 `docs/papers/<citekey>.md`；没有笔记的，在报告里请 Claude 补。
