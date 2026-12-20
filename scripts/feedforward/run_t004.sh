#!/usr/bin/env bash
# T004：一个模型在一块卡上依次跑全部场景。用法：bash scripts/feedforward/run_t004.sh <model> <gpu>
# 用卡前请先 nvidia-smi 确认该卡无人占用（AGENTS.md）。
set -u
MODEL=$1; GPU=$2
cd "$(dirname "$0")/../.."
source scripts/feedforward/env.sh
P=$UWGS_DATA/processed; O=$UWGS_OUT/T004
run() {  # run <dataset> <scene> <method_suffix> [额外参数]
  local ds=$1 sc=$2 suf=$3; shift 3
  local out=$O/$ds/$sc/$MODEL$suf
  if [ -f "$out/meta.json" ]; then echo "skip $out"; return; fi
  mkdir -p "$out"
  echo "[$(date +%T)] $ds/$sc $MODEL$suf"
  CUDA_VISIBLE_DEVICES=$GPU python scripts/feedforward/infer.py --model "$MODEL" --scene "$P/$ds/$sc" --out "$out" "$@" \
    > "$out/infer.log" 2>&1 || echo "FAILED $out"
  grep -v INFO "$out/infer.log" | tail -1
}
for sc in Curasao IUI3-RedSea JapaneseGradens-RedSea Panama; do run seathru_nerf $sc ""; done
for sc in coral_table_loop sub_pier tiny_canyon u_canyon; do run flsea_vi $sc ""; done
for i in 0 1 2 3 4 5; do
  run sotrue turbid${i}_trial1 "" --stride 2          # 主结果：隔帧取 129 张，三个模型都单次推理
  run sotrue turbid${i}_trial1 "_all"                 # 补充：全部 258 张（DA3 分块）
done
for d in $P/water3d/*/; do run water3d "$(basename $d)" ""; done
echo "[$(date +%T)] done $MODEL"
