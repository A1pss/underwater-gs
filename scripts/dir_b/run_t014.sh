#!/usr/bin/env bash
# T014：介质参数可辨识与去水复原（有限尝试），DTU-Water。
#   用法：bash scripts/dir_b/run_t014.sh <variant C1|C2|C3> <scene scanXX_LY> <gpu> [seed]
#   数据视图复用 T010 的 $UWGS_OUT/T010/data/<scene>（真值位姿 + DA3 先验）；基线 B6 直接用 T011 的结果。
#   C1 = B6 + 介质项在线性 RGB 里算（--medium_linear）
#   C2 = C1 + 高斯颜色只用 0 阶球谐（--sh_degree 0，去掉视角相关颜色，衰减只能由介质项解释）
#   C3 = 上限参照：线性介质固定为真值（β 换算到场景单位，--medium_init + --medium_lr 0），其余同 B6
# 输出 $UWGS_OUT/T014/<scene>/<variant>[_seedN]/。注意：本脚本运行期间不要原地修改。
set -euo pipefail
VAR=$1; SCENE=$2; GPU=$3; SEED=${4:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T014/$SCENE/$VAR; [ "$SEED" != 0 ] && O=${O}_seed$SEED
V=$UWGS_OUT/T010/data/$SCENE; S=$UWGS_DATA/processed/dtu_water/$SCENE
[ -d $V/prior ] || { echo "缺 $V/prior"; exit 1; }
mkdir -p $O
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
# 真值介质（场景单位）：σ = β（1/米）× scale_mat 尺度（毫米/单位）/ 1000
python - "$S" "$O/medium_gt.json" <<'PY'
import json, sys
import numpy as np
S, out = sys.argv[1], sys.argv[2]
m = json.load(open(f"{S}/meta.json"))
s = float(np.load(f"{S}/cameras.npz")["scale_mat_0"][0, 0]) / 1000.0
json.dump({"sigma_a": [b * s for b in m["beta_D"]], "sigma_b": [b * s for b in m["beta_B"]],
           "B_inf": m["B_inf_linear"], "m_per_unit": s}, open(out, "w"), indent=1)
PY
B6="--medium global --depth_weight trans --alpha_reg 0.02"
case $VAR in
  C1) MX="$B6 --medium_linear" ;;
  C2) MX="$B6 --medium_linear --sh_degree 0" ;;
  C3) MX="$B6 --medium_linear --medium_init $O/medium_gt.json --medium_lr 0" ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac
SX=""; [ "$SEED" != 0 ] && SX="--seed $SEED"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
PORT=$((9100 + GPU * 41 + SEED * 7 + RANDOM % 30))
cd $ROOT/external/PGSR
if [ ! -f $O/efficiency.json ] || ! grep -q train_min $O/efficiency.json; then
  python -m eval.efficiency track --out $O -- $ROOT/src/uwgs_b/train_b.py -s $V -m $O --eval -r 2 --ncc_scale 0.5 \
    --port $PORT --test_iterations -1 --quiet $MX $SX > $O/train.log 2>&1
fi
python $ROOT/src/uwgs_b/export_b.py -m $O --split test --out $O/test > $O/export.log 2>&1
python $ROOT/src/uwgs_b/export_b.py -m $O --split train --out $O/train >> $O/export.log 2>&1
cd $ROOT
cp $O/efficiency.json $O/test/efficiency.json
python -m eval.run_eval --task T014 --dataset dtu_water --scene $SCENE --method $VAR --seed $SEED --pred $O/test --gt $S \
  --resize-gt area --out $O/metrics.json > $O/run_eval.log 2>&1
python scripts/bench/eval_t010.py --run $O --scene $S > $O/eval_t010.log 2>&1
echo "done $VAR $SCENE seed$SEED"
