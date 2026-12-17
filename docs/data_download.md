# T002 数据集下载清单（由 Alps 下载）

整理于 2026-12-17。体积是用各站点接口查到的实际文件大小。所有文件放到服务器 `$UWGS_DATA/raw/<dataset>/`（`$UWGS_DATA=/shares2/mingde/ip/data`），原样放进去，不用解压，整理脚本会处理。

## 总览

| 批次 | 数据集 | 下载内容 | 体积 | 放到 | 用途 |
| --- | --- | --- | --- | --- | --- |
| 第一批（必需） | SeaThru-NeRF | `SeathruNeRF_dataset.zip`（4 个场景） | 0.62 GB | `raw/seathru_nerf/` | 渲染主基准，T003 |
| 第一批（必需） | DTU（2DGS 预处理） | `dtu.tar.gz`（15 个扫描，只用 3 个） | 3.56 GB | `raw/dtu/` | 2DGS/PGSR 复现，T005 |
| 第一批（必需） | DTU 官方真值 | `SampleSet.zip`、`Points.zip` | 6.91 + 6.97 GB | `raw/dtu/` | DTU 几何评测（Chamfer） |
| 第二批 | Water3D | 42 个场景，不要 `output/stereo/` | 约 17.5 GB | `raw/water3d/` | 前馈模型泛化、深度指标，T004 |
| 第二批 | SOTRUE | 6 档浊度 × trial1 的图像包 | 19.1 GB | `raw/sotrue/` | 方向 A 真实浊度实验 |
| 第二批 | FLSea-VI | 3 个序列的 `imgs/` + `depth/` + 标定文本 | 约 8.1 GB | `raw/flsea_vi/` | 方向 B 真实场景几何评估 |

第一批约 18 GB，第二批约 45 GB，合计约 63 GB。`/shares2` 现在剩约 340 GB，放得下。

SOTRUE 的代码仓库（位姿、标定、浊度记录，12 MB）我已经克隆到 `raw/sotrue/repo/`，不用再下。

## 1. SeaThru-NeRF（0.62 GB）

- 链接：https://drive.google.com/uc?export=download&id=1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT
- 放到：`$UWGS_DATA/raw/seathru_nerf/SeathruNeRF_dataset.zip`
- 服务器上可以直接用 `gdown`：

```bash
mkdir -p $UWGS_DATA/raw/seathru_nerf && cd $UWGS_DATA/raw/seathru_nerf
pip install gdown   # 任意环境
gdown 1RzojBFvBWjUUhuJb95xJPSNP3nJwZWaT
```

## 2. DTU

### 2a. 2DGS 预处理版（3.56 GB）

- 链接：https://drive.google.com/file/d/1ODiOu72tAGPTnhVn0cFZ9MvymDgcoHxQ （2DGS README 的 Drive 文件夹里的 `dtu.tar.gz`）
- 放到：`$UWGS_DATA/raw/dtu/dtu.tar.gz`
- 只有一个整包，不能只下 3 个扫描。
- 2DGS README 里的 Hugging Face 镜像 `dylanebert/2DGS` 现在打不开了，只能用 Drive。

```bash
mkdir -p $UWGS_DATA/raw/dtu && cd $UWGS_DATA/raw/dtu
gdown 1ODiOu72tAGPTnhVn0cFZ9MvymDgcoHxQ
```

### 2b. DTU 官方真值（共 13.9 GB）

- `SampleSet.zip`（6.91 GB）：https://roboimagedata2.compute.dtu.dk/data/MVS/SampleSet.zip
- `Points.zip`（6.97 GB）：https://roboimagedata2.compute.dtu.dk/data/MVS/Points.zip
- 放到：`$UWGS_DATA/raw/dtu/`
- 评测要用 `SampleSet` 里的观测掩膜和 `Points` 里的 `stl` 点云。都只有整包，解压后我只保留 scan24/37/105 的部分。
- 服务器不走代理也能连，但只有约 0.1 MB/s；走代理会快些。如果你本地下更快，传上来也行。
- 这一项只在 T005 做几何评测时才用到，可以晚一点下。

## 3. Water3D（约 17.5 GB）

- Hugging Face：https://huggingface.co/datasets/lsxi77777/Water3D ；国内 OpenXLab：https://openxlab.org.cn/datasets/lsxi7/Water3D
- 共 42 个场景（20 个 `cv_*`、22 个 `video_*`），核实了调研里说的 42 个。整个仓库 217 GB，但其中 199 GB 是 COLMAP 稠密重建的中间结果 `output/stereo/`（原始深度图和法线图），不需要。
- 每个场景要的内容：`images/`（原图）、`output/images/`（去畸变图）、`output/sparse/`（COLMAP 位姿）、`clean_depth_maps/`（清洗过的深度真值）、`output/fused.ply`（稠密点云）。
- 放到：`$UWGS_DATA/raw/water3d/`
- 下载命令（`huggingface_hub` 在 uwgs-ff 环境里有）。走 hf-mirror 是国内直连，不耗代理流量，但它偶尔会限流（429），中断了重新运行会续传：

```bash
export HF_ENDPOINT=https://hf-mirror.com     # 不用镜像就删掉这行
/shares2/mingde/miniconda3/envs/uwgs-ff/bin/hf download lsxi77777/Water3D --repo-type dataset \
  --local-dir $UWGS_DATA/raw/water3d \
  --include "*/images/*" "*/output/images/*" "*/output/sparse/*" "*/clean_depth_maps/*" "*/output/fused.ply" "README.md"
```

- 想省流量的话，可以先只下 5 个场景（加 `--include` 时把 `*/` 换成具体场景名，例如 `cv_1173/images/*`），约 2~3 GB。我建议直接下全部 42 个场景：它的主体是深度真值，泛化测试场景越多结论越稳。

## 4. SOTRUE（19.1 GB）

- 仓库：https://gitlab.com/apl-ocean-engineering/public_datasets/sotrue （已克隆到 `raw/sotrue/repo/`）
- 6 档浊度（约 0、2、5、7、10、13 NTU），每档两次重复（trial1、trial2）。建议先只下 **trial1 的图像包**，6 个共 19.1 GB。trial2 再要 19.2 GB，等方向 A 的实验真正要做重复性分析时再下。ROS bag（34 GB）和图像包内容重复，不要下。
- 放到：`$UWGS_DATA/raw/sotrue/`

| 文件 | 大小 |
| --- | --- |
| https://s3.us-west-1.wasabisys.com/sotrue/turbid0_trial1_images.tar | 3.07 GB |
| https://s3.us-west-1.wasabisys.com/sotrue/turbid1_trial1_images.tar | 3.11 GB |
| https://s3.us-west-1.wasabisys.com/sotrue/turbid2_trial1_images.tar | 3.18 GB |
| https://s3.us-west-1.wasabisys.com/sotrue/turbid3_trial1_images.tar | 3.21 GB |
| https://s3.us-west-1.wasabisys.com/sotrue/turbid4_trial1_images.tar | 3.25 GB |
| https://s3.us-west-1.wasabisys.com/sotrue/turbid5_trial1_images.tar | 3.28 GB |

```bash
mkdir -p $UWGS_DATA/raw/sotrue && cd $UWGS_DATA/raw/sotrue
for l in 0 1 2 3 4 5; do curl -L -C - -O https://s3.us-west-1.wasabisys.com/sotrue/turbid${l}_trial1_images.tar; done
```

服务器不走代理连不上这个地址。

## 5. FLSea-VI（约 8.1 GB）

- Kaggle：https://www.kaggle.com/datasets/viseaonlab/flsea-vi （CC BY-NC-SA 4.0，整包 92 GB）。另有双目版 https://www.kaggle.com/datasets/viseaonlab/flsea-stereo （91 GB），暂不需要。
- 选 FLSea 不选 SQUID：FLSea 能下到，而且是连续序列、带逐帧深度真值。
- 建议 3 个序列，只要 `imgs/` 和 `depth/`（`seaErra/` 是增强后的图像，不要）：

| 序列 | 帧数 | imgs + depth |
| --- | --- | --- |
| red_sea/coral_table_loop | 1017 | 2.55 GB |
| red_sea/sub_pier | 1091 | 3.04 GB |
| canyons/tiny_canyon | 958 / 1012 | 2.54 GB |

两个红海序列加一个峡谷序列，覆盖两种水体和地形。每个序列之后只取一段 100~300 帧的连续片段做重建。

- Kaggle 网页只能整包下载，所以我写了按文件下载的脚本。需要你的 Kaggle API token（Kaggle 网站 Settings → API → Create New Token，把 `kaggle.json` 放到服务器的 `~/.kaggle/kaggle.json`）：

```bash
/shares2/mingde/miniconda3/envs/uwgs-ff/bin/python scripts/data/download_flsea.py \
  --out $UWGS_DATA/raw/flsea_vi \
  --seqs red_sea/coral_table_loop red_sea/sub_pier canyons/tiny_canyon --parts imgs depth
```

先加 `--dry-run` 可以只列出文件数和总大小，不下载。
