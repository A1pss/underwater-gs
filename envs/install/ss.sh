#!/bin/bash
# uwgs-ss：SeaSplat 单独环境。其 diff_gaussian_rasterization 是 dxyang 的分叉，与原版 3DGS 同名，不能共存于 uwgs-gs
# 按作者 README：Python 3.10，torch 2.1.0+cu121
set -ex
source "$(dirname "$0")/common.sh"
export CUDA_HOME=/usr/local/cuda-12.2 PATH=/usr/local/cuda-12.2/bin:$PATH
E=uwgs-ss
[ -d $CONDA_ROOT/envs/$E ] || $CONDA_ROOT/bin/conda create -y -n $E python=3.10 pip
# 优先用 $WHEELS 里 curl 预下的 wheel（pip 直接下 torch 很慢）
ls $WHEELS/torch-2.1.0+cu121-cp310*.whl >/dev/null 2>&1 && envpy $E -m pip install $WHEELS/torch-2.1.0+cu121-cp310*.whl $WHEELS/torchvision-0.16.0+cu121-cp310*.whl $WHEELS/torchaudio-2.1.0+cu121-cp310*.whl || envpy $E -m pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 -f $TORCH_CU121
# requirements.txt 是作者环境的 pip freeze，里面钉了 torch==2.0.1+cu118 等，与 README 的 torch 2.1.0+cu121 冲突；
# 去掉 torch/torchvision/triton 这几行，其余按原版本装
grep -v -i -E "^(torch|torchvision|torchaudio|triton)==" $EXT/seasplat/requirements.txt > /tmp/seasplat_req_$$.txt
C=$(mktemp); printf "torch==2.1.0+cu121\ntorchvision==0.16.0+cu121\n" > $C
PIP_CONSTRAINT=$C envpy $E -m pip install -r /tmp/seasplat_req_$$.txt
# 新版 setuptools 已去掉 pkg_resources，子模块的 setup.py 还要用
envpy $E -m pip install "setuptools<70" wheel ninja
envpy $E -m pip install --no-build-isolation $EXT/seasplat/submodules/diff-gaussian-rasterization $EXT/seasplat/submodules/simple-knn
echo SS_DONE
