# T002 下载并整理数据集

> 数据集由用户 Alps 下载（节省代理流量，见 AGENTS.md“下载与流量”）。代理先列出每个数据集要下载的文件、链接、体积和目标路径交给用户，拿到数据后再整理。

- 依赖：T001（需要 `$UWGS_DATA` 与 `uwgs-gs` 环境里的 COLMAP 或 pycolmap）
- 对应工作计划：第 5 步
- 产出：`$UWGS_DATA/raw/`、`$UWGS_DATA/processed/` 下的数据，`scripts/data/` 下的下载与整理脚本，`docs/datasets.md` 数据说明，`reports/T002.md`

## 背景

| 数据集 | 在论文中的用途 | 优先级 |
| --- | --- | --- |
| SeaThru-NeRF（4 个场景） | 渲染主基准；后续合成浊度实验的底图 | 最高 |
| DTU（空气中，部分扫描） | 只用于验证 2DGS / PGSR 复现和几何评测脚本是否正确 | 高 |
| Water3D | 前馈模型与重建的泛化测试，深度指标 | 中 |
| SOTRUE | 真实的逐级浊度、同一轨迹，方向 A 的真实数据实验 | 中 |
| FLSea（首选）或 SQUID | 带深度参考的真实水下场景，方向 B 的真实数据几何评估 | 中 |

## 要做的事

### 1. SeaThru-NeRF

- 下载：SeaThru-NeRF 官方仓库 README 给出的 Google Drive 链接 https://drive.google.com/uc?export=download&id=1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT （项目页 https://sea-thru-nerf.github.io/ ）。
- 四个场景：Curaçao、IUI3-RedSea、JapaneseGradens-RedSea、Panama。每个场景含 `images_wb/`、`sparse/0/`（COLMAP 结果）、`poses_bounds.npy`。
- WaterSplatting 用 COLMAP 的 `image_undistorter` 对其做了去畸变（命令见 WaterSplatting README）。请同时保留两份：原始版和去畸变版，整理成下文的统一格式。之后所有方法默认用**去畸变版**，在报告中写明。
- 生成测试划分：按文件名排序，下标 `i % 8 == 0` 的为测试集，写进 `split.json`。与 SeaThru-NeRF 论文的划分核对一致（WaterSplatting README 说明它的划分与 SeaThru-NeRF 论文一致，与 nerfstudio 默认划分不同）。

### 2. DTU（空气中）

- 用 2DGS 提供的预处理版（Google Drive：https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9 ，或 Hugging Face：https://huggingface.co/datasets/dylanebert/2DGS ），以及 DTU 官方真值点云（https://roboimagedata.compute.dtu.dk/?page_id=36 ，需要 `SampleSet` 与 `Points`）。
- 先只准备 3 个扫描：scan24、scan37、scan105。T005 跑通后再视需要补齐 15 个标准扫描。

### 3. Water3D

- 下载：Hugging Face https://huggingface.co/datasets/lsxi77777/Water3D （国内可用 OpenXLab：https://openxlab.org.cn/datasets/lsxi7/Water3D ）。
- 先看清楚数据内容并写进 `docs/datasets.md`：场景数（调研中记为 42 个，请核实）、每个场景帧数、分辨率、有没有位姿和深度真值、真值来源。
- 体积太大时先下载 5 个代表性场景（覆盖不同水体与浊度），在报告中列出所选场景。

### 4. SOTRUE

- 入口：https://depts.washington.edu/uwaplopal/datasets/sotrue.html ，页面指向一个 GitLab 仓库，数据说明和下载方式在那里。
- 重点核实并写进 `docs/datasets.md`：浊度分几档、每档的帧数、是否提供相机位姿真值或标定、双目内外参、是否同一轨迹。这几项决定方向 A 的真实数据实验怎么设计，**请在报告中优先回答**。

### 5. FLSea 或 SQUID（二选一，首选 FLSea）

- FLSea（论文 arXiv:2302.12772）是前视的连续图像序列，带深度真值，更适合多视角重建。SQUID 是少量双目图像对，不是连续序列，只在 FLSea 下载不到时使用。
- 两者都由海法大学 Viseaon 实验室发布，下载入口请从其网站或论文中查找，在报告中写明最终链接。
- 先下载 2–3 个序列，每个序列取一段 100–300 帧的连续片段用于重建。

### 6. 统一格式

所有数据整理为 COLMAP 风格，便于各 3DGS 系代码直接读取：

```
$UWGS_DATA/processed/<dataset>/<scene>/
├── images/              # 去畸变后的 RGB 图像
├── sparse/0/            # cameras.bin, images.bin, points3D.bin（若官方提供或 COLMAP 能跑通）
├── split.json           # {"train": [...文件名], "test": [...文件名]}
├── depth_gt/            # 若有深度真值：与图像同名的 .npy（float32，单位米，无效处为 0）
├── poses_gt.txt         # 若有位姿真值：每行 文件名 qw qx qy qz tx ty tz（world-to-camera）
├── mesh_gt.ply          # 若有网格或点云真值
└── meta.json            # 来源链接、原始分辨率、下采样倍数、单位、备注
```

- 没有官方 COLMAP 结果的场景，用 COLMAP 跑一次（默认参数，记录注册率）。这个注册率本身就是后续实验的数据，记进 `meta.json`。
- 整理脚本放在 `scripts/data/<dataset>.py`，要求从 `raw/` 到 `processed/` 可重复运行。

## 验收标准

- SeaThru-NeRF 四个场景和 DTU 三个扫描已整理完毕，能被 T003、T005 直接使用。
- `docs/datasets.md` 对每个数据集写明：链接、下载日期、体积、场景列表、有哪些真值、许可协议。
- `reports/T002.md` 回答 SOTRUE 的四个核实问题，并说明选了 FLSea 还是 SQUID。

## 注意事项

- Google Drive 大文件可以用 `gdown`；服务器无法访问时在报告中说明，Alps 可以在本地下载后上传。
- 原始数据放 `raw/` 后不要再改动，所有处理都输出到 `processed/`。
- 留意每个数据集的许可协议，只用于学术研究。
