#!/usr/bin/env bash
# T005：SeaThru-NeRF 上直接训练 2DGS / PGSR（不加介质建模，作者默认超参，30k 步），渲染测试视角、提网格，统一脚本评测。
#   用法：bash scripts/baselines/run_t005_seathru.sh <2dgs|pgsr> <scene> <gpu>
# 分辨率 -r 1（同 T003）；--eval 的测试集为按文件名排序 i % 8 == 0，与 split.json 一致。
# 输出 $UWGS_OUT/T005/seathru_nerf/<scene>/<method>/
set -euo pipefail
M=$1; SCENE=$2; GPU=$3
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
S=$UWGS_DATA/processed/seathru_nerf/$SCENE
O=$UWGS_OUT/T005/seathru_nerf/$SCENE/$M
PORT=$((6300 + GPU * 11 + ${#SCENE}))
mkdir -p $O
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
if [ "$M" = 2dgs ]; then
  cd $ROOT/external/2d-gaussian-splatting
  python -m eval.efficiency track --out $O -- train.py -s $S -m $O --eval -r 1 --port $PORT --test_iterations -1 > $O/train.log 2>&1
  python render.py -s $S -m $O --skip_train > $O/render.log 2>&1   # 测试视角 + 默认 TSDF 网格
  R=test/ours_30000/renders; BYORDER="--by-order"
else
  # PGSR 读 sparse/ 平铺文件；split.json 里的名字带扩展名，PGSR 按无扩展名匹配会得到空训练集，
  # 所以视图里不放 split.json，让它回落到按文件名排序 i % 8 == 0（与 split.json 相同）。
  V=$UWGS_OUT/T005/data/seathru_nerf/$SCENE; mkdir -p $V/sparse
  ln -sfn $S/images $V/images; ln -sfn $S/sparse/0 $V/sparse/0
  for f in $S/sparse/0/*; do ln -sfn $f $V/sparse/$(basename $f); done
  cd $ROOT/external/PGSR
  python -m eval.efficiency track --out $O -- train.py -s $V -m $O --eval -r 1 --port $PORT > $O/train.log 2>&1
  python render.py -m $O --skip_train > $O/render.log 2>&1
  R=test/ours_30000/renders; BYORDER=""
fi
cd $ROOT
python -m eval.run_eval --task T005 --dataset seathru_nerf --scene $SCENE --method $M --pred $O --gt $S \
  --renders-subdir $R $BYORDER > $O/run_eval.log 2>&1
echo "done $M $SCENE"
