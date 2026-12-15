#!/bin/bash
# T001 环境搭建脚本
# 从零重建三个 conda 环境

set -e

echo "=== 开始搭建 conda 环境 ==="

# 1. 创建 uwgs-gs 环境（3DGS 系：3DGS, SeaSplat, 2DGS, PGSR）
echo "创建 uwgs-gs 环境（Python 3.10）..."
conda create -y -n uwgs-gs python=3.10 pip

# 安装 PyTorch 2.3.1 + cu121（兼容性版本）
echo "安装 PyTorch for uwgs-gs..."
conda run -n uwgs-gs pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# 2. 创建 uwgs-ws 环境（WaterSplatting）
echo "创建 uwgs-ws 环境（Python 3.8）..."
conda create -y -n uwgs-ws python=3.8 pip

# WaterSplatting 使用 CPU 版本（CUDA 11.8 与系统不兼容）
echo "安装 PyTorch for uwgs-ws (CPU only)..."
conda run -n uwgs-ws pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 3. 创建 uwgs-ff 环境（前馈模型：Wat3R, DA3, VGGT）
echo "创建 uwgs-ff 环境（Python 3.10）..."
conda create -y -n uwgs-ff python=3.10 pip

# 安装 PyTorch 2.5.1 + cu121
echo "安装 PyTorch for uwgs-ff..."
conda run -n uwgs-ff pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "=== conda 环境创建完成 ==="

# 验证
echo ""
echo "=== 验证环境 ==="
echo "uwgs-gs:"
conda run -n uwgs-gs python -c "import torch; print(f'  PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Available: {torch.cuda.is_available()}')"

echo "uwgs-ws:"
conda run -n uwgs-ws python -c "import torch; print(f'  PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Available: {torch.cuda.is_available()}')"

echo "uwgs-ff:"
conda run -n uwgs-ff python -c "import torch; print(f'  PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Available: {torch.cuda.is_available()}')"

echo ""
echo "=== 下一步 ==="
echo "1. 克隆第三方代码到 external/ 目录（使用 --recursive 获取子模块）"
echo "2. 为每个环境安装对应代码的依赖"
echo "3. 下载模型权重到 \$UWGS_DATA/weights/"
