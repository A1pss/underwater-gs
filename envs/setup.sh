#!/bin/bash
# T001：从零重建四个 conda 环境（uwgs-gs / uwgs-ss / uwgs-ws / uwgs-ff）
# 前提：external/ 已按 envs/baselines.yaml 克隆到指定 commit（含子模块）；
#       系统有 /usr/local/cuda-12.2 与 /usr/local/cuda-11.8；代理见 envs/install/common.sh
# 各段相互独立，可以单独运行 envs/install/<名>.sh
set -e
cd "$(dirname "$0")"
CONDA=/shares2/mingde/miniconda3/bin/conda

# 1. uwgs-gs：3DGS、2DGS、PGSR
$CONDA create -y -n uwgs-gs python=3.10 pip
/shares2/mingde/miniconda3/envs/uwgs-gs/bin/pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1+cu121 -f https://mirrors.aliyun.com/pytorch-wheels/cu121/
bash install/gs.sh

# 2. uwgs-ss：SeaSplat（脚本内自行创建环境）
bash install/ss.sh

# 3. uwgs-ws：WaterSplatting
$CONDA create -y -n uwgs-ws python=3.8 pip
bash install/ws.sh

# 4. uwgs-ff：Wat3R、DA3、VGGT
$CONDA create -y -n uwgs-ff python=3.10 pip
/shares2/mingde/miniconda3/envs/uwgs-ff/bin/pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 -f https://mirrors.aliyun.com/pytorch-wheels/cu121/
bash install/ff.sh

# 5. 冒烟测试
bash check.sh
