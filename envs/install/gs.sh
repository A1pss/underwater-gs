#!/bin/bash
# uwgs-gs：3DGS、2DGS、PGSR（torch 2.3.1+cu121，nvcc 用系统 CUDA 12.2）
set -ex
source "$(dirname "$0")/common.sh"
export CUDA_HOME=/usr/local/cuda-12.2 PATH=/usr/local/cuda-12.2/bin:$PATH
E=uwgs-gs
C=$(mktemp); printf "torch==2.3.1+cu121\ntorchvision==0.18.1+cu121\n" > $C; export PIP_CONSTRAINT=$C PIP_FIND_LINKS=$TORCH_CU121
envpy $E -m pip install plyfile tqdm opencv-python joblib open3d==0.18.0 lpips trimesh mediapy scikit-image ninja pytest "numpy<2"
envpy $E -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
envpy $E -m pip install --no-build-isolation $EXT/gaussian-splatting/submodules/diff-gaussian-rasterization $EXT/gaussian-splatting/submodules/simple-knn $EXT/gaussian-splatting/submodules/fused-ssim
envpy $E -m pip install --no-build-isolation $EXT/2d-gaussian-splatting/submodules/diff-surfel-rasterization
envpy $E -m pip install --no-build-isolation $EXT/PGSR/submodules/diff-plane-rasterization
echo GS_DONE
