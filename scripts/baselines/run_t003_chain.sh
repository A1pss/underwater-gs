#!/usr/bin/env bash
# T003：一张卡上按顺序跑一个场景的全部流程（3DGS 训练已另行启动时等待它结束）：
# 3DGS 评测 → WaterSplatting 训练+评测 → SeaSplat 训练+评测。每张卡同一时间只训练一个模型，保证计时可比。
# 用法：bash scripts/baselines/run_t003_chain.sh <scene> <gpu>
set -uo pipefail
SCENE=$1; GPU=$2; B=/shares2/mingde/ip/scripts/baselines
while pgrep -f "train.py -s /shares2/mingde/ip/data/processed/seathru_nerf/$SCENE " >/dev/null; do sleep 20; done
bash $B/post_t003.sh 3dgs $SCENE $GPU
bash $B/train_watersplatting.sh $SCENE $GPU && bash $B/post_t003.sh water_splatting $SCENE $GPU
bash $B/train_seasplat.sh $SCENE $GPU && bash $B/post_t003.sh seasplat $SCENE $GPU
echo "chain done $SCENE"
