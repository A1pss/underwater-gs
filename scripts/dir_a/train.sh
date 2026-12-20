#!/usr/bin/env bash
# T007：在一个数据视图上训练。用法：bash scripts/dir_a/train.sh <ws|uwgsa> <dataset> <scene> <init> <gpu> [seed]
#   ws    = 原版 water-splatting（不优化位姿）
#   uwgsa = uwgs-a（WaterSplatting + 训练视角位姿联合优化，位姿 lr 1e-4）
#   uwgsa3 = uwgs-a-lr3（位姿 lr 1e-3，学习率选择用）
#   uwgsaoff = uwgs-a 关闭位姿优化（验证插件关闭时与原版一致）
#   a2...  = uwgs-a2（T008，读前馈深度先验）。名字 a2[m][u|c|t|ct][L<λ>][D<千步>]：
#            m = 介质闭式初始化；u/c/t/ct = 深度先验权重 均匀/置信度/透射率/置信度×透射率；
#            L0p3 = λ 0.3（默认 3）；D7 = λ 在 7k 步内降到 0（默认 15k）。例：a2mct、a2ctL0p3D7
# 输出 $UWGS_OUT/T007/<dataset>/<scene>/<ws|uwgsa>_<init>[_seedN]/（ns/ 下是 nerfstudio 输出）
# 分辨率：seathru_nerf 原分辨率（同 T003）；sotrue 2 倍下采样。初始点少于 1000 个时改用随机初始化。
set -euo pipefail
METHOD=$1; DS=$2; SCENE=$3; INIT=$4; GPU=$5; SEED=${6:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
D=$UWGS_OUT/T007/data/$DS/$SCENE/$INIT
M=$UWGS_OUT/T007/$DS/$SCENE/${METHOD}_$INIT; [ "$SEED" != 0 ] && M=${M}_seed$SEED
mkdir -p "$M"
A2X=""
case $METHOD in ws) NSM=water-splatting ;; uwgsa) NSM=uwgs-a ;; uwgsa3) NSM=uwgs-a-lr3 ;; uwgsaoff) NSM=uwgs-a ;;
  a2*) NSM=uwgs-a2
    if [[ $METHOD =~ ^a2(m?)(u|c|t|ct)?(L([0-9p]+))?(D([0-9]+))?$ ]]; then
      [ -n "${BASH_REMATCH[1]}" ] && A2X="$A2X --pipeline.model.medium-init True"
      case "${BASH_REMATCH[2]}" in u) W=uniform ;; c) W=conf ;; t) W=trans ;; ct) W=conf_trans ;; *) W=none ;; esac
      A2X="$A2X --pipeline.model.depth-weight $W"
      [ -n "${BASH_REMATCH[4]}" ] && A2X="$A2X --pipeline.model.depth-lambda ${BASH_REMATCH[4]//p/.}"
      [ -n "${BASH_REMATCH[6]}" ] && A2X="$A2X --pipeline.model.depth-decay-steps ${BASH_REMATCH[6]}000"
    else echo "bad a2 method $METHOD"; exit 1; fi ;;
  *) echo "unknown $METHOD"; exit 1 ;; esac
case $DS in sotrue) DSF=2 ;; *) DSF=1 ;; esac
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-ws
NPTS=$(python -c "
import sys; sys.path.insert(0,'$ROOT/external/water-splatting')
from pathlib import Path; p=Path('$D/sparse/0')
if (p/'points3D.bin').exists():
    import struct; print(struct.unpack('<Q', open(p/'points3D.bin','rb').read(8))[0])
else:
    print(sum(1 for l in open(p/'points3D.txt') if l.strip() and not l.startswith('#')))")
EXTRA=""; [ "$NPTS" -lt 1000 ] && EXTRA="--pipeline.model.random-init True"
[ "$METHOD" = uwgsaoff ] && EXTRA="$EXTRA --pipeline.model.camera-optimizer.mode off"
EXTRA="$EXTRA $A2X"
cd $ROOT/external/water-splatting
CMD="python -m eval.efficiency track --out $M --module nerfstudio.scripts.train -- $NSM \
 --vis tensorboard --machine.seed $SEED --output-dir $M/ns --experiment-name $SCENE --timestamp seed$SEED $EXTRA \
 colmap --downscale-factor $DSF --colmap-path sparse/0 --images-path images --data $D"
echo "OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD  # init_points=$NPTS" > $M/cmd.txt
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD > $M/train.log 2>&1
