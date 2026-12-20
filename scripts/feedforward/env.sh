# T004 公共环境：source scripts/feedforward/env.sh
source /shares2/mingde/miniconda3/etc/profile.d/conda.sh
conda activate uwgs-ff
export UWGS_DATA=${UWGS_DATA:-/shares2/mingde/ip/data}
export UWGS_OUT=${UWGS_OUT:-/shares2/mingde/ip/outputs}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONIOENCODING=utf-8 LC_ALL=C.UTF-8 OMP_NUM_THREADS=8
