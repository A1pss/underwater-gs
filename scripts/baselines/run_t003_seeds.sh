#!/usr/bin/env bash
# T003：一张卡上为一个场景补跑 seed 1、2（3DGS → WaterSplatting → SeaSplat），每步训练后导出并评测。
# 已跑过的组合（目录里已有 metrics.json）会跳过。用法：bash scripts/baselines/run_t003_seeds.sh <scene> <gpu>
set -uo pipefail
SCENE=$1; GPU=$2; B=/shares2/mingde/ip/scripts/baselines; O=/shares2/mingde/ip/outputs/T003/seathru_nerf/$SCENE
for m in 3dgs water_splatting seasplat; do
  for sd in 1 2; do
    [ -f $O/${m}_seed$sd/metrics.json ] && continue
    SEED=$sd bash $B/train_$( [ $m = 3dgs ] && echo 3dgs || ([ $m = seasplat ] && echo seasplat || echo watersplatting) ).sh $SCENE $GPU \
      && bash $B/post_t003.sh ${m}_seed$sd $SCENE $GPU
  done
done
echo "seeds done $SCENE"
