# 数据集说明

数据根目录 `$UWGS_DATA=/shares2/mingde/ip/data`。原样下载的文件在 `raw/<dataset>/`，整理后的统一格式在 `processed/<dataset>/<scene>/`（格式见 [tasks/T002](../tasks/T002-datasets.md#6-统一格式)）。整理脚本在 `scripts/data/<dataset>.py`，都能从 `raw/` 重复生成 `processed/`。下载命令见 [data_download.md](data_download.md)。

下载日期都是 2026-12-17/18。

## 总表

| 数据集 | processed 目录 | 场景 | 位姿真值 | 深度真值 | 几何真值 | 许可 |
| --- | --- | --- | --- | --- | --- | --- |
| SeaThru-NeRF | `seathru_nerf/`（去畸变，默认）、`seathru_nerf_distorted/` | 4 | 无（官方 COLMAP） | 无 | 无 | 学术研究，照片版权归 Matan Yuval |
| DTU（2DGS 预处理） | `dtu/` | 3（scan24/37/105） | 有（DTU 标定） | 无 | 有（结构光点云 + 观测掩膜） | DTU MVS，学术研究 |
| Water3D | `water3d/` | 42 | 无（官方 COLMAP） | 20 个 cv_ 场景有（清洗后的 COLMAP MVS 深度，非米制） | COLMAP 稠密点云 | Apache-2.0 |
| SOTRUE | `sotrue/` | 6 档浊度 × trial1 | 有（电机编码器，米） | 无 | 无 | 见 SOTRUE 仓库 |
| FLSea-VI | `flsea_vi/` | 4 个序列各一段（150 张） | 无 | 有（Metashape 摄影测量，米） | 无 | CC BY-NC-SA 4.0 |

## SeaThru-NeRF

- 链接：https://drive.google.com/uc?export=download&id=1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT （项目页 https://sea-thru-nerf.github.io/ ）
- 体积：0.62 GB（zip）
- 内容：`images_wb/`（作者缩放并全局白平衡后的 PNG）、`sparse/0/`（COLMAP，OPENCV 相机）、`poses_bounds.npy`。原始线性图像要找作者索取，没有。
- 整理：两份。`seathru_nerf/` 用 COLMAP `image_undistorter`（pycolmap 实现）去畸变成 PINHOLE，之后所有方法默认用这一份；`seathru_nerf_distorted/` 是原图 + 原 sparse。测试集为按文件名排序后 `i % 8 == 0`。

| 场景 | 图像数 | 测试 | 原分辨率 | 去畸变后 |
| --- | --- | --- | --- | --- |
| Curasao | 21 | 3 | 1776×1182 | 1794×1188 |
| IUI3-RedSea | 29 | 4 | 1370×913 | 1383×917 |
| JapaneseGradens-RedSea | 20 | 3 | 1370×913 | 1384×918 |
| Panama | 18 | 3 | 1776×1182 | 1795×1188 |

## DTU（空气中）

- 预处理版：2DGS 的 Drive 文件夹 https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9 里的 `dtu.tar.gz`（3.56 GB，15 个扫描）。README 里的 Hugging Face 镜像已失效。
- 官方真值：https://roboimagedata.compute.dtu.dk/?page_id=36 ，`SampleSet.zip`（6.91 GB）和 `Points.zip`（6.97 GB）。只解出了三个扫描用到的 `ObsMask*_10.mat`、`Plane*.mat`、`stl*_total.ply`，放在 `raw/dtu/official/`。
- 整理：`images/` 是 RGBA PNG，alpha 为物体掩膜（2DGS 约定）；`sparse/0` 由 2DGS 用真值位姿三角化，坐标是归一化的（物体约在单位球内），乘 `cameras.npz` 里的 `scale_mat_0` 回到真值点云的毫米坐标；`gt/` 链接官方真值。按 DTU 惯例全部图像参与训练。

| 扫描 | 图像数 | 分辨率 |
| --- | --- | --- |
| scan24 | 49 | 1554×1162 |
| scan37 | 49 | 1554×1162 |
| scan105 | 64 | 1554×1162 |

## Water3D

- 链接：https://huggingface.co/datasets/lsxi77777/Water3D （国内 OpenXLab：https://openxlab.org.cn/datasets/lsxi7/Water3D ），Wat3R（ECCV 2026）论文的评测集。
- 体积：仓库共 217 GB，其中 199 GB 是 COLMAP 稠密重建中间结果 `output/stereo/`（原始深度图 + 法线图）。只下了 `images/`、`output/images/`、`output/sparse/`、`clean_depth_maps/`、`output/fused.ply`，共 17 GB。
- 场景数：42 个，核实无误。20 个 `cv_*`（帧数 10~200），22 个 `video_*`（帧数 16~161）。分辨率大多是宽 2000 左右，`video_15196554` 是竖拍。
- 真值来源：位姿和点云都是官方用 COLMAP 从这些图像重建的（不是独立传感器真值），尺度任意、非米制。深度真值是清洗过的 COLMAP MVS geometric 深度，**只有 20 个 `cv_*` 场景有**；`video_*` 场景官方没有清洗版，Wat3R 评测脚本会退回用 `output/stereo/depth_maps/` 里的原始 MVS 深度（这部分没下，只取 geometric 约 13.6 GB）。
- 整理：`images` 链接到去畸变图 `output/images`，`depth_gt/` 是 `.npy` float32（无效处为 0），`mesh_gt.ply` 链接 `fused.ply`。Wat3R 官方评测可直接用 `raw/water3d/`。
- 注册率（已注册 / 原图）：大多数场景 100%；不足的有 cv_1136（16/60）、cv_1181（68/69）、cv_1370（72/78）、video_15196554（48/123）、video_33847329（62/92）。逐场景数值见各 `meta.json`。

## SOTRUE

- 链接：https://gitlab.com/apl-ocean-engineering/public_datasets/sotrue （OCEANS 2025 论文 “A Dataset for the Assessment of Underwater SLAM Degradation in Turbid Water”）。仓库（位姿、标定、浊度记录）克隆在 `raw/sotrue/repo/`。
- 体积：图像包每个约 3.1 GB，只下了 6 档 × trial1，共 19.1 GB。trial2 另有 19.2 GB，ROS bag 34 GB，未下。
- 采集：UW-APL 水池里，Trisect 双目相机（两台硬件同步的 Sony IMX392 单色全局快门，1920×1216，10 Hz）装在 WAVE 测试台上，沿同一条轨迹重复运动，每次往水里加玉米淀粉提高浊度。
- 浊度：6 档，名义约 0、2、5、7、10、13 NTU，每档 2 次重复。用仓库里的浊度计记录算出各次采集期间的中位数：0、2、6、7、9、12 NTU。
- 每档帧数：约 772 对双目图像（约 77 秒）。整理时左目每 3 帧取 1 帧，每档 257~258 张，各档取同样的帧号。
- 位姿真值：有。来自测试台电机编码器和正运动学，是左目相机中心的位姿（米，水池任意原点，各档同一坐标系），官方已插值到每张图像的时间戳。和 COLMAP 在清水档的结果比对：Sim3 对齐后相机中心误差 3.2 mm（RMSE），朝向差约 1°，说明真值姿态就是相机光学坐标系约定，可以直接用。
- 标定：有。左右目 ROS 格式内参、畸变（plumb_bob）、校正和投影矩阵，基线约 7.6 cm。
- 同一轨迹：是。
- 整理：左目去畸变（内参不变）；`sparse/0` 用真值位姿 + 本档图像的 SIFT 匹配三角化；`sparse_sfm/0` 是 COLMAP 自己的 SfM 结果（若成功）。右目图像暂未整理。
- 新视角合成划分（T007 起）：用 T004 的隔帧子集（每档 258 张按文件名排序后隔一取一，129 张），子集内按文件名排序 `i % 8 == 0` 为测试（17 张），其余 112 张训练；训练和评测都用 2 倍下采样（960×608，面积平均）。

| 档 | 名义 NTU | 实测中位 NTU | 图像数 | SfM 注册率 | SfM 轨迹误差 | 真值位姿三角化点数 |
| --- | --- | --- | --- | --- | --- | --- |
| turbid0 | 0 | 0 | 258 | 100% | 3.2 mm | 47176 |
| turbid1 | 2 | 2 | 257 | 98.1% | 102 mm | 7123 |
| turbid2 | 5 | 6 | 258 | 0（建图失败） | — | 9 |
| turbid3 | 7 | 7 | 258 | 0 | — | 0 |
| turbid4 | 10 | 9 | 257 | 0 | — | 0 |
| turbid5 | 13 | 12 | 257 | 0 | — | 0 |

从 5 NTU 起画面几乎只剩散射光（见 [reports/figs/T002_sotrue_turbidity.jpg](../reports/figs/T002_sotrue_turbidity.jpg)），SIFT 每张只检测到个位数到几十个特征点。

## FLSea-VI

- 链接：https://www.kaggle.com/datasets/viseaonlab/flsea-vi （论文 arXiv:2302.12772），CC BY-NC-SA 4.0，整包 92 GB。双目版 https://www.kaggle.com/datasets/viseaonlab/flsea-stereo （91 GB）暂不用。
- 选 FLSea 而不是 SQUID：FLSea 能下到，是连续序列，且有逐帧深度真值（Agisoft Metashape 摄影测量）。
- 内容：两个地点共 12 个序列（canyons 4 个、red_sea 8 个），每个序列有 `imgs/`、`depth/`（`*_SeaErra_abs_depth.tif`）、`seaErra/`（增强图）和 IMU；每个地点有 `calibration/`。
- 下载：用 Alps 的 Kaggle token（`~/.kaggle/access_token`）按文件下，`python scripts/data/download_flsea.py --seqs <site>/<seq> --parts imgs depth`。Kaggle 并发会被限流（429），只能串行，约 700 个文件/小时。下了 4 个序列的 `imgs/` 和 `depth/`，共约 16.8 GB（11990 个文件，无失败）：red_sea/coral_table_loop、red_sea/sub_pier、canyons/tiny_canyon、canyons/u_canyon。u_canyon 与 coral_table_loop 是 Wat3R 在 FLSea 上的评测序列。
- 整理：`python scripts/data/flsea.py`。每个序列取连续 300 帧、隔 2 帧取 1 帧（150 张，约 30 秒，`i % 8 == 0` 测试，19 张）。按各地点 kalibr 标定去畸变成 PINHOLE（内参不变，968×608）：**red_sea 是 equidistant（鱼眼）模型，canyons 是 radtan**。深度同样去畸变（最近邻），存成米制 `.npy`。没有位姿真值，`sparse/0` 是 COLMAP（SIFT、全量匹配、固定内参、增量建图）。
- 已知小问题：pycolmap 跑完 u_canyon 后进程退出时会段错误（exit 139），输出文件已全部写好，不影响结果。
- COLMAP 质量检查：把 COLMAP 稀疏点投到各帧，和深度真值比，得到 COLMAP→米的尺度（`colmap_to_metric_scale`）、所有点比值的相对偏差（`colmap_scale_rel_mad`）、各帧中位比值之间的偏差（`colmap_scale_drift`，看尺度漂移）。两项都小于约 5%~10% 才算重建可信。
- 红海序列的坑：平坦海底、视差小，增量建图很不稳定。按“深度有效率最高”自动选的片段，COLMAP 在后半段坏掉（单帧内稀疏点深度和真值负相关，尺度漂移 30%~50%）。深度真值和图像逐帧看过是对齐的，问题在 COLMAP。所以这两个序列人工指定了片段起点（脚本里的 `CLIP_START`），并且建图换随机种子最多跑 5 次，保留和深度真值最一致的一次（每次尝试的结果记在 `meta.json` 的 `colmap_attempts`）。**深度真值参与了挑选 COLMAP 结果**，用这两个序列评深度时要在论文里说明。

| 序列 | 有深度的帧 | 片段起点 | 深度有效率 | 注册 | 稀疏点 | COLMAP→米 | 相对偏差 | 尺度漂移 | 建图次数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| coral_table_loop | 1017 | 0（人工） | 0.59 | 150/150 | 57541 | 0.317 | 3.6% | 2.0% | 2 |
| sub_pier | 1091 | 790（人工） | 0.78 | 150/150 | 56545 | 0.590 | 3.9% | 2.6% | 2 |
| tiny_canyon | 958 | 100（自动） | 0.89 | 150/150 | 12992 | 0.137 | 0.4% | 0.2% | 1 |
| u_canyon | 2895 | 290（自动） | 0.99 | 150/150 | 11150 | 0.355 | 1.2% | 1.3% | 1 |

## DTU-Water（T009 合成）

- 位置：`processed/dtu_water/scan<id>_L<k>/`，15 个标准扫描 × 4 档（L0–L3），由 `scripts/data/dtu_water.py` 从 `processed/dtu/` 生成，约 3.5 GB。
- 成像模型：线性 RGB 中 I = J·exp(−β_D z) + B∞·(1 − exp(−β_B z))，z 为米；掩膜外为开阔水体（像素 = B∞）。β_D = c·[1.00, 0.55, 0.45]，β_B = c·[0.35, 0.55, 0.65]，B∞ = [0.05, 0.35, 0.45]，c = 0 / 0.75 / 1.5 / 3.0。物体区域红通道平均透射率 1.00 / 0.61 / 0.37 / 0.15。
- 内容：`images/`（RGB，不带 alpha）、`depth_gt/`（结构光点云投影的真值深度，只含直接命中像素，归一化坐标，0 = 无效）、`depth_fill/`（补全版，仅用于合成）、`split.json`（按文件名排序 `i % 8 == 0` 为测试，42 训练 / 7 测试）、`meta.json`（参数与逐视角透射率）；`sparse/`、`cameras.npz`、`mask/`、`gt/` 链接到 `processed/dtu/<scan>/`。
- 真值深度反投影与 stl 的平均距离 0.16–0.23 mm。细节与局限见 `reports/T009.md`。
