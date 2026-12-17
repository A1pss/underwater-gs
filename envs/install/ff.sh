#!/bin/bash
# uwgs-ff：Wat3R、Depth-Anything-3、VGGT（torch 2.5.1+cu121）
set -ex
source "$(dirname "$0")/common.sh"
export CUDA_HOME=/usr/local/cuda-12.2 PATH=/usr/local/cuda-12.2/bin:$PATH
E=uwgs-ff
# 锁住 torch 版本，防止依赖解析时被升级
C=$(mktemp); printf "torch==2.5.1+cu121\ntorchvision==0.20.1+cu121\n" > $C; export PIP_CONSTRAINT=$C PIP_FIND_LINKS=$TORCH_CU121
envpy $E -m pip install xformers==0.0.28.post3
envpy $E -m pip install -e $EXT/vggt
envpy $E -m pip install -e $EXT/Wat3R
envpy $E -m pip install -e $EXT/Depth-Anything-3
echo FF_DONE
