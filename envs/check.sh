#!/bin/bash
# T001 冒烟测试：每个环境检查 torch/CUDA，并 import 该环境的全部扩展与模型包
R=/shares2/mingde/miniconda3/envs
T='import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
run(){ echo "== $1"; (cd /tmp && $R/$1/bin/python -c "$T; $2; print('imports OK')") 2>&1 | tail -3; }
run uwgs-gs "import diff_gaussian_rasterization, simple_knn._C, fused_ssim, diff_surfel_rasterization, diff_plane_rasterization, pytorch3d.transforms"
run uwgs-ss "import diff_gaussian_rasterization, simple_knn._C"
run uwgs-ws "import tinycudann, nerfstudio, water_splatting"
run uwgs-ff "import xformers, vggt, wat3r, depth_anything_3"
