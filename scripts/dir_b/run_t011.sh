#!/usr/bin/env bash
# T011：UW-PGSR 训练 + 导出 + 评测。
#   用法：bash scripts/dir_b/run_t011.sh <variant> <scene> <gpu> [seed]
#   scene：DTU-Water 场景（scan24_L2 等，数据视图复用 T010 的 $UWGS_OUT/T010/data/<scene>）
#          或 SeaThru-NeRF 场景（Curasao 等，数据视图复用 T005 的 $UWGS_OUT/T005/data/seathru_nerf/<scene>）
#   variant：B0 = 介质关闭（应与 PGSR 一致，正确性检查）；B1 = 全局介质；B2 = 方向介质；B1d = B1 但介质项不回传深度梯度
# 输出 $UWGS_OUT/T011/<scene>/<variant>[_seedN]/。注意：本脚本运行期间不要原地修改。
set -euo pipefail
VAR=$1; SCENE=$2; GPU=$3; SEED=${4:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T011/$SCENE/$VAR; [ "$SEED" != 0 ] && O=${O}_seed$SEED
mkdir -p $O
if [[ $SCENE == scan* ]]; then
  DS=dtu_water; V=$UWGS_OUT/T010/data/$SCENE; S=$UWGS_DATA/processed/dtu_water/$SCENE; RES="-r 2"; RGT="--resize-gt area"; BYO=""
  [ -d $V/sparse ] || { echo "缺数据视图 $V：先跑一次 scripts/bench/run_t010b.sh"; exit 1; }
else
  DS=seathru_nerf; V=$UWGS_OUT/T005/data/seathru_nerf/$SCENE; S=$UWGS_DATA/processed/seathru_nerf/$SCENE; RES="-r 1"; RGT=""; BYO=""
  [ -d $V/sparse ] || { echo "缺数据视图 $V：先跑一次 scripts/baselines/run_t005_seathru.sh pgsr"; exit 1; }
fi
case $VAR in
  B0) MX="--medium off" ;;
  B1) MX="--medium global" ;;
  B2) MX="--medium dir" ;;
  B1d) MX="--medium global --medium_depth_detach" ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac
SX=""; [ "$SEED" != 0 ] && SX="--seed $SEED"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
PORT=$((6700 + GPU * 41 + SEED * 7 + RANDOM % 30))
cd $ROOT/external/PGSR
if [ ! -f $O/efficiency.json ] || ! grep -q train_min $O/efficiency.json; then
  python -m eval.efficiency track --out $O -- $ROOT/src/uwgs_b/train_b.py -s $V -m $O --eval $RES --ncc_scale 0.5 \
    --port $PORT --test_iterations -1 --quiet $MX $SX > $O/train.log 2>&1
fi
python $ROOT/src/uwgs_b/export_b.py -m $O --split test --out $O/test > $O/export.log 2>&1
[ $DS = dtu_water ] && python $ROOT/src/uwgs_b/export_b.py -m $O --split train --out $O/train >> $O/export.log 2>&1
cd $ROOT
cp $O/efficiency.json $O/test/efficiency.json
python -m eval.run_eval --task T011 --dataset $DS --scene $SCENE --method $VAR --seed $SEED --pred $O/test --gt $S \
  $RGT --out $O/metrics.json > $O/run_eval.log 2>&1
[ $DS = dtu_water ] && python scripts/bench/eval_t010.py --run $O --scene $S > $O/eval_t010.log 2>&1
echo "done $VAR $SCENE seed$SEED"
