# CLAUDE.md

本仓库的工作规则写在 [AGENTS.md](AGENTS.md)，协作约定写在 [docs/collaboration.md](docs/collaboration.md)，两者对 Claude 同样适用。

Claude 在本仓库的职责：

- 在 `tasks/` 写任务说明，维护 [tasks/README.md](tasks/README.md) 总表。
- 在 `docs/papers/` 写文献笔记，维护 [docs/metrics.md](docs/metrics.md)。
- 读 `reports/` 和 `results/`，核对结果，给出下一步任务。

注意：

- 用户本地的论文文件夹（Windows 上的 `postgraduate-ip`）与本仓库是两套东西，不要互相拉取或推送。
- 本项目不开分支、不走 PR，直接在 `main` 上提交和推送（用户 2026-12-15 确认）。推送前先拉取，不要 force push。
- 与用户沟通用中文。
- 数据集和其他大体积下载（单项超过几 GB 或总量超过约 10 GB）不要自己下，列出名称、链接、体积、目标路径，让用户来下；环境依赖、代码、模型权重可以直接下载（用户 2026-12-17 确定，详见 AGENTS.md“下载与流量”）。写任务说明时也按这条写。
