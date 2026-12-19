#!/usr/bin/env bash
# T003：原版 3DGS 在一个 SeaThru-NeRF 场景上训练（作者默认超参，30k 步，seed=0），记录训练时间与峰值显存。
# 用法：bash scripts/baselines/train_3dgs.sh <scene> [gpu]
# 分辨率：-r 1（原分辨率）。3DGS 默认会把宽 >1600 的图缩到 1600，这里改为原分辨率，与 WaterSplatting（--downscale-factor 1）一致。
set -euo pipefail
SCENE=$1; GPU=${2:-0}; PORT=$((6100 + GPU))  # 每个任务用不同的 network_gui 端口，避免并行冲突
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
S=$UWGS_DATA/processed/seathru_nerf/$SCENE
M=$UWGS_OUT/T003/seathru_nerf/$SCENE/3dgs
mkdir -p "$M"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
cd $ROOT/external/gaussian-splatting
CMD="python -m eval.efficiency track --out $M -- train.py -s $S -m $M --eval -r 1 --port $PORT"
echo "CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD  # cwd=external/gaussian-splatting commit $(git rev-parse --short HEAD)" > $M/cmd.txt
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD > $M/train.log 2>&1
