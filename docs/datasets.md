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
| FLSea-VI | 未下载 | 计划 3 个序列 | 待核实 | 有（Metashape 摄影测量，米） | 无 | CC BY-NC-SA 4.0 |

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
- 计划下载 red_sea/coral_table_loop（1017 帧）、red_sea/sub_pier（1091 帧）、canyons/tiny_canyon（958 帧）的 `imgs/` 和 `depth/`，共约 8.1 GB。Kaggle 下载要登录，等 Alps 提供 API token。
