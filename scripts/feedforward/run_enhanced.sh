#!/usr/bin/env bash
# T004 补充：SOTRUE 1~5 档增强图像上推理。用法：bash scripts/feedforward/run_enhanced.sh <model> <gpu>
MODEL=$1; GPU=$2
cd "$(dirname "$0")/../.."; source scripts/feedforward/env.sh
for lv in 1 2 3 4 5; do
  S=$UWGS_OUT/T004/enhanced/sotrue/turbid${lv}_trial1; O=$UWGS_OUT/T004/sotrue/turbid${lv}_trial1/${MODEL}_enh
  [ -f $O/meta.json ] && continue; mkdir -p $O
  CUDA_VISIBLE_DEVICES=$GPU python scripts/feedforward/infer.py --model $MODEL --scene $S --out $O > $O/infer.log 2>&1 || echo FAILED $O
done
