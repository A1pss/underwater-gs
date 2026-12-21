#!/usr/bin/env bash
# T012：UW-PGSR 在真实水下数据（FLSea-VI、SOTRUE）上的训练 + 导出 + 评测。
#   用法：bash scripts/dir_b/run_t012.sh <variant> <dataset> <scene> <gpu> [seed]
#   dataset：flsea_vi（视图 $UWGS_OUT/T007/data/flsea_vi/<scene>/da3，DA3 位姿，原分辨率）
#            sotrue  （视图 $UWGS_OUT/T007/data/sotrue/<scene>/gt，真值位姿，-r 2）
#   variant：B0 = 介质关闭（即 PGSR）；B0p = 介质关闭 + DA3 先验；B5 = 介质 + 透明度稀疏；B6 = 介质 + 透射率加权先验 + 透明度稀疏
# 输出 $UWGS_OUT/T012/<dataset>/<scene>/<variant>[_seedN]/。注意：本脚本运行期间不要原地修改。
set -euo pipefail
VAR=$1; DS=$2; SCENE=$3; GPU=$4; SEED=${5:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T012/$DS/$SCENE/$VAR; [ "$SEED" != 0 ] && O=${O}_seed$SEED
mkdir -p $O
S=$UWGS_DATA/processed/$DS/$SCENE
case $DS in
  flsea_vi) V0=$UWGS_OUT/T007/data/flsea_vi/$SCENE/da3; RES="-r 1"; RGT="" ;;
  sotrue)   V0=$UWGS_OUT/T007/data/sotrue/$SCENE/gt;    RES="-r 2"; RGT="--resize-gt area" ;;
  *) echo "unknown dataset $DS"; exit 1 ;;
esac
# PGSR 直接读 <source>/sparse/{cameras,images,points3D}.bin（不读 sparse/0），另建一个只含软链接的视图
V=$UWGS_OUT/T012/data/$DS/$SCENE
if [ ! -d $V/sparse ]; then
  mkdir -p $V/sparse
  ln -sfn $(readlink -f $V0/images) $V/images
  [ -e $V0/prior ] && ln -sfn $(readlink -f $V0/prior) $V/prior
  for f in $(readlink -f $V0/sparse/0)/*; do ln -sfn $f $V/sparse/$(basename $f); done
fi
case $VAR in
  B0) MX="--medium off" ;;
  B0p) MX="--medium off --depth_weight uniform" ;;
  B5) MX="--medium global --alpha_reg 0.02" ;;
  B6) MX="--medium global --depth_weight trans --alpha_reg 0.02" ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac
SX=""; [ "$SEED" != 0 ] && SX="--seed $SEED"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
PORT=$((7900 + GPU * 41 + SEED * 7 + RANDOM % 30))
cd $ROOT/external/PGSR
if [ ! -f $O/efficiency.json ] || ! grep -q train_min $O/efficiency.json; then
  python -m eval.efficiency track --out $O -- $ROOT/src/uwgs_b/train_b.py -s $V -m $O --eval $RES --ncc_scale 0.5 \
    --port $PORT --test_iterations -1 --quiet $MX $SX > $O/train.log 2>&1
fi
python $ROOT/src/uwgs_b/export_b.py -m $O --split test --out $O/test > $O/export.log 2>&1
cd $ROOT
cp $O/efficiency.json $O/test/efficiency.json
python -m eval.run_eval --task T012 --dataset $DS --scene $SCENE --method $VAR --seed $SEED --pred $O/test --gt $S \
  $RGT --out $O/metrics.json > $O/run_eval.log 2>&1
if [ $DS = flsea_vi ]; then   # T008 口径：测试视角渲染深度 vs 米制真值，每场景一个全局中值尺度
  python - "$O/test/depth" "$S/depth_gt" "$O/depth_metrics.json" <<'PY'
import json, sys
from eval.depth_metrics import evaluate, load_dir
m, _ = evaluate(load_dir(sys.argv[1]), load_dir(sys.argv[2]), align="median")
open(sys.argv[3], "w").write(json.dumps(m, indent=1)); print(m)
PY
fi
echo "done $VAR $DS $SCENE seed$SEED"
