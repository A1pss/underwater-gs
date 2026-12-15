#!/bin/bash
# T001 环境检查脚本

echo "=== 检查 external 目录 ==="
ls -la /shares2/mingde/ip/external/

echo ""
echo "=== 检查 conda 环境 ==="
conda env list

echo ""
echo "=== uwgs-gs PyTorch 版本 ==="
conda run -n uwgs-gs python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Available: {torch.cuda.is_available()}')"

echo ""
echo "=== uwgs-ws PyTorch 版本 ==="
conda run -n uwgs-ws python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Available: {torch.cuda.is_available()}')"

echo ""
echo "=== uwgs-ff PyTorch 版本 ==="
conda run -n uwgs-ff python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, Available: {torch.cuda.is_available()}')"
