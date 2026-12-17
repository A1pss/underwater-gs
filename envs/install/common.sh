# 公共设置：镜像、代理、CUDA 架构、conda 路径
# PyPI 与 PyTorch wheel 走国内镜像直连（快且不耗代理流量）；只有 GitHub 源码安装走代理
export http_proxy=${http_proxy:-http://127.0.0.1:27897} https_proxy=${https_proxy:-http://127.0.0.1:27897}
export no_proxy=localhost,127.0.0.1,mirrors.aliyun.com,mirrors.ustc.edu.cn,hf-mirror.com
# 阿里云 PyPI 对 pip 限速（curl 正常），改用中科大镜像
export PIP_INDEX_URL=https://mirrors.ustc.edu.cn/pypi/simple/
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
export TORCH_CUDA_ARCH_LIST="8.9"
export MAX_JOBS=16
CONDA_ROOT=/shares2/mingde/miniconda3
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
EXT=$REPO/external
TORCH_CU121=https://mirrors.aliyun.com/pytorch-wheels/cu121/
TORCH_CU118=https://mirrors.aliyun.com/pytorch-wheels/cu118/
envpy(){ $CONDA_ROOT/envs/$1/bin/python "${@:2}"; }
WHEELS=${UWGS_DATA:-/shares2/mingde/ip/data}/wheels   # 可选：预先用 curl 下好的大 wheel（pip 直接下 torch 时常很慢）
