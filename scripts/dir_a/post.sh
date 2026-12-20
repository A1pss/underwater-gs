#!/usr/bin/env bash
# T007：训练完成后导出与评测。用法：bash scripts/dir_a/post.sh <dataset> <scene> <run> <gpu>
#   run 例如 uwgsa_da3、ws_colmap_seed1；数据视图由 run 名里的 init 决定。
# 1) eval_ttpo.py 导出 direct/ 与 ttpo/（测试视角位姿对齐后）；2) 统一评测脚本分别写 direct/、ttpo/ 的 metrics.json
set -euo pipefail
DS=$1; SCENE=$2; RUN=$3; GPU=$4
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
M=$UWGS_OUT/T007/$DS/$SCENE/$RUN
INIT=$(echo $RUN | sed -E 's/^(ws|uwgsa3|uwgsaoff|uwgsa|a2[A-Za-z0-9]*)_//; s/_seed[0-9]+$//')
SEED=$(echo $RUN | grep -oE 'seed[0-9]+$' | grep -oE '[0-9]+' || echo 0)
GT=$UWGS_OUT/T007/data/$DS/$SCENE/$INIT
CFG=$(ls $M/ns/$SCENE/*/seed$SEED/config.yml)
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT OMP_NUM_THREADS=8
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-ws
cd $ROOT/external/water-splatting
python $ROOT/scripts/dir_a/eval_ttpo.py --config $CFG --out $M > $M/eval_ttpo.log 2>&1
conda activate uwgs-gs; cd $ROOT
RES=""; [ "$DS" = sotrue ] && RES="--resize-gt area"
for SUB in direct ttpo; do
  python -m eval.run_eval --task T007 --dataset $DS --scene $SCENE --method ${RUN%_seed*}_$SUB --seed $SEED \
    --pred $M/$SUB --gt $GT $RES > $M/$SUB/run_eval.log 2>&1
done
echo "done $DS/$SCENE/$RUN"
