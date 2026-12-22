#!/usr/bin/env bash
# T013：A+B 端到端（位姿与初始化来源 × 表面重建模型），DTU-Water。
#   用法：bash scripts/e2e/run_t013.sh <variant B0|B6> <source colmap|da3> <scene> <gpu> [seed]
#   数据视图 $UWGS_OUT/T013/data/<scene>/<source>（scripts/e2e/poses_t013.py 生成，位姿与初始点云来自该来源，split.json 固定原划分）
#   B0 = 介质关闭（等价 PGSR）；B6 = UW-PGSR 最终配置（全局介质 + 透射率加权 DA3 先验 + 透明度稀疏 0.02）
#   输出 $UWGS_OUT/T013/<scene>/<source>_<variant>[_seedN]/；评测：eval.run_eval（渲染，测试视角用预测位姿，只评有位姿的测试帧，见 $V/evalgt）+ scripts/e2e/eval_t013.py
set -euo pipefail
VAR=$1; SRC=$2; SCENE=$3; GPU=$4; SEED=${5:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T013/$SCENE/${SRC}_$VAR; [ "$SEED" != 0 ] && O=${O}_seed$SEED
V=$UWGS_OUT/T013/data/$SCENE/$SRC; S=$UWGS_DATA/processed/dtu_water/$SCENE
[ -f $V/split.json ] || { echo "缺数据视图 $V"; exit 1; }
mkdir -p $O
case $VAR in
  B0) MX="--medium off" ;;
  B6) MX="--medium global --depth_weight trans --alpha_reg 0.02" ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac
SX=""; [ "$SEED" != 0 ] && SX="--seed $SEED"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
PORT=$((7300 + GPU * 41 + SEED * 7 + RANDOM % 30))
cd $ROOT/external/PGSR
if [ ! -f $O/efficiency.json ] || ! grep -q train_min $O/efficiency.json; then
  python -m eval.efficiency track --out $O -- $ROOT/src/uwgs_b/train_b.py -s $V -m $O --eval -r 2 --ncc_scale 0.5 \
    --port $PORT --test_iterations -1 --quiet $MX $SX > $O/train.log 2>&1
fi
python $ROOT/src/uwgs_b/export_b.py -m $O --split test --out $O/test > $O/export.log 2>&1
python $ROOT/src/uwgs_b/export_b.py -m $O --split train --out $O/train >> $O/export.log 2>&1
cd $ROOT
cp $O/efficiency.json $O/test/efficiency.json
python -m eval.run_eval --task T013 --dataset dtu_water --scene $SCENE --method ${SRC}_$VAR --seed $SEED --pred $O/test --gt $V/evalgt \
  --resize-gt area --out $O/metrics.json > $O/run_eval.log 2>&1
python scripts/e2e/eval_t013.py --run $O --scene $S > $O/eval_t013.log 2>&1
echo "done ${SRC}_$VAR $SCENE seed$SEED"
