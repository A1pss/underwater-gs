#!/bin/bash
# uwgs-ws：WaterSplatting，按作者说明 Python 3.8、torch 2.1.2+cu118、nerfstudio 1.1.4
# 驱动 535 支持 cu118；nvcc 用系统自带的 /usr/local/cuda-11.8，不需要 conda cuda-toolkit
set -ex
source "$(dirname "$0")/common.sh"
export CUDA_HOME=/usr/local/cuda-11.8 PATH=/usr/local/cuda-11.8/bin:$PATH
E=uwgs-ws
envpy $E -m pip install --upgrade "pip<25"
envpy $E -c "import torch; assert torch.__version__=='2.1.2+cu118'" 2>/dev/null || { envpy $E -m pip uninstall -y torch torchvision torchaudio functorch tinycudann || true; ls $WHEELS/torch-2.1.2+cu118-cp38*.whl >/dev/null 2>&1 && envpy $E -m pip install $WHEELS/torch-2.1.2+cu118-cp38*.whl $WHEELS/torchvision-0.16.2+cu118-cp38*.whl || envpy $E -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 -f $TORCH_CU118; }
envpy $E -m pip install ninja
envpy $E -c "import tinycudann" 2>/dev/null || envpy $E -m pip install --no-build-isolation "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
envpy $E -m pip install nerfstudio==1.1.4
cd $EXT/water-splatting && envpy $E -m pip install --no-use-pep517 -e .
echo WS_DONE
