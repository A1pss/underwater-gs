#!/usr/bin/env bash
# T011：UW-PGSR 训练 + 导出 + 评测。
#   用法：bash scripts/dir_b/run_t011f.sh <variant> <scene> <gpu> [seed]
#   scene：DTU-Water 场景（scan24_L2 等，数据视图复用 T010 的 $UWGS_OUT/T010/data/<scene>）
#          或 SeaThru-NeRF 场景（Curasao 等，数据视图复用 T005 的 $UWGS_OUT/T005/data/seathru_nerf/<scene>）
#   variant：B0 = 介质关闭（应与 PGSR 一致，正确性检查）；B1 = 全局介质；B2 = 方向介质；B1d = B1 但介质项不回传深度梯度；
#            B4 = B1 + DA3 深度先验（置信度 × 透射率加权，λ 0.3，15k 步降到 0）；B4t = 只用透射率加权；B5/B5s = B1 + 透明度稀疏（λ 0.02/0.05）；B6 = B4t + B5；B0p = 介质关闭 + 先验（均匀权重）；B7 = B4t + 介质项不回传深度梯度
# run_t011f.sh 是 run_t011e.sh 的副本（原脚本有任务在跑，不能原地改），多了 B7 = B4t + 介质项不回传深度梯度（有先验锚定深度时，介质只负责解释颜色）。
# SeaThru 场景的 DA3 先验：python scripts/bench/prior_t010.py --scene <scene> --dataset seathru_nerf。
# 输出 $UWGS_OUT/T011/<scene>/<variant>[_seedN]/。注意：本脚本运行期间不要原地修改。
set -euo pipefail
VAR=$1; SCENE=$2; GPU=$3; SEED=${4:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T011/$SCENE/$VAR; [ "$SEED" != 0 ] && O=${O}_seed$SEED
mkdir -p $O
if [[ $SCENE == scan* ]]; then
  DS=dtu_water; V=$UWGS_OUT/T010/data/$SCENE; S=$UWGS_DATA/processed/dtu_water/$SCENE; RES="-r 2"; RGT="--resize-gt area"; BYO=""
  if [ ! -d $V/images_2 ]; then   # 数据视图（与 run_t010b.sh 相同）
    mkdir -p $V/sparse; ln -sfn $S/images $V/images; ln -sfn $(readlink -f $S/sparse)/0 $V/sparse/0
    for f in $(readlink -f $S/sparse)/0/*; do ln -sfn $f $V/sparse/$(basename $f); done
    /shares2/mingde/miniconda3/envs/uwgs-gs/bin/python - "$S" "$V" <<'PY'
import json, sys
from pathlib import Path
from PIL import Image
S, V = Path(sys.argv[1]), Path(sys.argv[2])
sp = json.loads((S / "split.json").read_text())
for n, k in [("train", "train"), ("val", "test"), ("test", "test")]:
    (V / f"{n}_list.txt").write_text("\n".join(sp[k]) + "\n")
d = V / "images_2"; d.mkdir(exist_ok=True)
for p in sorted((S / "images").glob("*.png")):
    if not (d / p.name).exists():
        im = Image.open(p).convert("RGB"); im.resize((im.width // 2, im.height // 2), Image.BOX).save(d / p.name)
PY
  fi
else
  DS=seathru_nerf; V=$UWGS_OUT/T005/data/seathru_nerf/$SCENE; S=$UWGS_DATA/processed/seathru_nerf/$SCENE; RES="-r 1"; RGT=""; BYO=""
  [ -d $V/sparse ] || { echo "缺数据视图 $V：先跑一次 scripts/baselines/run_t005_seathru.sh pgsr"; exit 1; }
fi
case $VAR in
  B0) MX="--medium off" ;;
  B1) MX="--medium global" ;;
  B2) MX="--medium dir" ;;
  B1d) MX="--medium global --medium_depth_detach" ;;
  B4) MX="--medium global --depth_weight conf_trans" ;;
  B4t) MX="--medium global --depth_weight trans" ;;
  B5) MX="--medium global --alpha_reg 0.02" ;;
  B5s) MX="--medium global --alpha_reg 0.05" ;;
  B6) MX="--medium global --depth_weight trans --alpha_reg 0.02" ;;
  B0p) MX="--medium off --depth_weight uniform" ;;
  B7) MX="--medium global --depth_weight trans --medium_depth_detach" ;;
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
