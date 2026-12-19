#!/usr/bin/env bash
# T003：WaterSplatting 在一个 SeaThru-NeRF 场景上训练（作者默认超参，15k 步，seed=0），记录训练时间与峰值显存。
# 用法：bash scripts/baselines/train_watersplatting.sh <scene> [gpu]
# 划分：nerfstudio colmap 解析器按 COLMAP image_id 排序后取 i%8==0，与按文件名排序的 split.json 不一致。
#      这里在 $UWGS_OUT/T003/ws_data/<scene>/ 建一个软链接视图（images、sparse 指向 processed），
#      并写 train_list.txt / val_list.txt / test_list.txt，让解析器直接按 split.json 划分，不改第三方代码。
set -euo pipefail
SCENE=$1; GPU=${2:-0}; SEED=${SEED:-0}   # 补跑其他种子：SEED=1 bash ...，输出到 water_splatting_seed1（不进主表）
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
S=$UWGS_DATA/processed/seathru_nerf/$SCENE
D=$UWGS_OUT/T003/ws_data/$SCENE
M=$UWGS_OUT/T003/seathru_nerf/$SCENE/water_splatting; [ "$SEED" != 0 ] && M=${M}_seed$SEED
mkdir -p "$D" "$M"
ln -sfn "$S/images" "$D/images"; ln -sfn "$S/sparse" "$D/sparse"
python3 - "$S/split.json" "$D" <<'PY'
import json, sys
sp = json.load(open(sys.argv[1]))
for name, key in [("train", "train"), ("val", "test"), ("test", "test")]:
    open(f"{sys.argv[2]}/{name}_list.txt", "w").write("\n".join(sp[key]) + "\n")
PY
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-ws
cd $ROOT/external/water-splatting
CMD="python -m eval.efficiency track --out $M --module nerfstudio.scripts.train -- water-splatting \
 --vis tensorboard --machine.seed $SEED --output-dir $M/ns --experiment-name $SCENE --timestamp seed$SEED \
 colmap --downscale-factor 1 --colmap-path sparse/0 --images-path images --data $D"
echo "CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD  # cwd=external/water-splatting commit $(git rev-parse --short HEAD)" > $M/cmd.txt
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT $CMD > $M/train.log 2>&1
