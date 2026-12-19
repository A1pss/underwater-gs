#!/usr/bin/env bash
# T003：训练完成后的导出与评测。用法：bash scripts/baselines/post_t003.sh <3dgs|water_splatting|seasplat> <scene> [gpu]
# 1) 导出测试视角 renders/、depth/（介质方法另有 restored/、medium.json），测 FPS；
# 2) 跑方法自带的评测（交叉核对用）；3) 用统一评测脚本写 metrics.json。
set -euo pipefail
METHOD=$1; SCENE=$2; GPU=${3:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
S=$UWGS_DATA/processed/seathru_nerf/$SCENE
M=$UWGS_OUT/T003/seathru_nerf/$SCENE/$METHOD
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT
source "$(conda info --base)/etc/profile.d/conda.sh"
case $METHOD in
  3dgs*)
    conda activate uwgs-gs; cd $ROOT/external/gaussian-splatting
    python $ROOT/scripts/eval/render_3dgs.py -m $M
    python $ROOT/scripts/baselines/export_depth_3dgs.py -m $M
    python render.py -m $M --skip_train > $M/official_render.log 2>&1
    python metrics.py -m $M > $M/official_metrics.log 2>&1 ;;
  seasplat*)
    conda activate uwgs-ss; cd $ROOT/external/seasplat
    python $ROOT/scripts/baselines/export_seasplat.py -m $M ;;   # 自带评测已在 train.py 末尾写入 eval_metrics.json
  water_splatting*)
    conda activate uwgs-ws; cd $ROOT/external/water-splatting
    CFG=$(ls $M/ns/$SCENE/water-splatting/seed*/config.yml)
    python $ROOT/scripts/baselines/export_watersplatting.py --config $CFG --out $M
    ns-eval --load-config $CFG --output-path $M/ns_eval.json > $M/ns_eval.log 2>&1 ;;
esac
conda activate uwgs-gs; cd $ROOT
python -m eval.run_eval --task T003 --dataset seathru_nerf --scene $SCENE --method $METHOD --pred $M --gt $S
