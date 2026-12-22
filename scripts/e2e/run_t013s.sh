#!/usr/bin/env bash
# T013：SOTRUE 上的 A+B 端到端（位姿与初始化来源 × 表面重建模型）。
#   用法：bash scripts/e2e/run_t013s.sh <variant B0|B6> <source colmap|da3> <scene turbid0_trial1|turbid1_trial1> <gpu> [seed]
#   数据视图 $UWGS_OUT/T013/data/sotrue/<scene>/<source>（scripts/e2e/sotrue_view_t013.py 生成，T007 的 129 张与划分，-r 2）
#   输出 $UWGS_OUT/T013/sotrue/<scene>/<source>_<variant>[_seedN]/；渲染指标只在有位姿的测试帧上算（evalgt/）
set -euo pipefail
VAR=$1; SRC=$2; SCENE=$3; GPU=$4; SEED=${5:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T013/sotrue/$SCENE/${SRC}_$VAR; [ "$SEED" != 0 ] && O=${O}_seed$SEED
V=$UWGS_OUT/T013/data/sotrue/$SCENE/$SRC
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
PORT=$((8500 + GPU * 41 + SEED * 7 + RANDOM % 30))
cd $ROOT/external/PGSR
if [ ! -f $O/efficiency.json ] || ! grep -q train_min $O/efficiency.json; then
  python -m eval.efficiency track --out $O -- $ROOT/src/uwgs_b/train_b.py -s $V -m $O --eval -r 2 --ncc_scale 0.5 \
    --port $PORT --test_iterations -1 --quiet $MX $SX > $O/train.log 2>&1
fi
python $ROOT/src/uwgs_b/export_b.py -m $O --split test --out $O/test > $O/export.log 2>&1
cd $ROOT
cp $O/efficiency.json $O/test/efficiency.json
python -m eval.run_eval --task T013 --dataset sotrue --scene $SCENE --method ${SRC}_$VAR --seed $SEED --pred $O/test --gt $V/evalgt \
  --resize-gt area --out $O/metrics.json > $O/run_eval.log 2>&1
echo "done ${SRC}_$VAR $SCENE seed$SEED"
