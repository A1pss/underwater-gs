#!/usr/bin/env bash
# T003：SeaSplat 在一个 SeaThru-NeRF 场景上训练（README 命令：--do_seathru --seathru_from_iter 10000，其余为作者默认，30k 步），seed=0。
# 用法：bash scripts/baselines/train_seasplat.sh <scene> [gpu]
# SeaSplat 把输出写到 <source>/experiments/<日期>/<exp>，为了不往 processed 数据目录里写东西，
# 这里在 $UWGS_OUT/T003/ss_data/<scene>/ 建软链接视图（images、sparse），并把 experiments/<日期>/seasplat 预先链接到正式输出目录。
# 分辨率 -r 1（原分辨率），与另外两个方法一致；SeaSplat 默认会把宽 >1600 的图缩到 1600。
set -euo pipefail
SCENE=$1; GPU=${2:-0}; PORT=$((6200 + GPU)); SEED=${SEED:-0}  # SEED≠0 时输出到 seasplat_seed<SEED>
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
S=$UWGS_DATA/processed/seathru_nerf/$SCENE
D=$UWGS_OUT/T003/ss_data/$SCENE
EXP=seasplat; [ "$SEED" != 0 ] && EXP=seasplat_seed$SEED
M=$UWGS_OUT/T003/seathru_nerf/$SCENE/$EXP
mkdir -p "$D" "$M"
ln -sfn "$S/images" "$D/images"; ln -sfn "$S/sparse" "$D/sparse"
TODAY=$(date +%m%d%Y); mkdir -p "$D/experiments/$TODAY"; ln -sfn "$M" "$D/experiments/$TODAY/$EXP"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-ss
cd $ROOT/external/seasplat
CMD="python -m eval.efficiency track --out $M -- train.py -s $D --exp $EXP --eval -r 1 --seed $SEED --port $PORT --do_seathru --seathru_from_iter 10000"
echo "OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD  # cwd=external/seasplat commit $(git rev-parse --short HEAD)" > $M/cmd.txt
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD > $M/train.log 2>&1
