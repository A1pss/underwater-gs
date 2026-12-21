#!/usr/bin/env bash
# T012 效率测量：scan24_L2 上各方法独占一块卡训练一次（种子 9，输出到 *_seed9，不覆盖主结果），再测测试视角渲染 FPS。
#   用法：bash scripts/bench/eff_t012.sh <3dgs|2dgs|pgsr|ws|a2|uwpgsr> <gpu>
# 用 gpu_chain.py --also-busy-if-own 排队，保证每卡只有一个任务；启动前卡上不能有别人的进程。
set -euo pipefail
M=$1; GPU=$2; SC=scan24_L2
ROOT=/shares2/mingde/ip; : "${UWGS_OUT:=$ROOT/outputs}"
if [ $M = uwpgsr ]; then
  bash $ROOT/scripts/dir_b/run_t011f.sh B6 $SC $GPU 9
  O=$UWGS_OUT/T011/$SC/B6_seed9; R=$ROOT/external/PGSR; K=uwpgsr
else
  bash $ROOT/scripts/bench/run_t010b.sh $M $SC $GPU 9
  O=$UWGS_OUT/T010/$SC/${M}_seed9
  case $M in 3dgs) R=$ROOT/external/gaussian-splatting ;; 2dgs) R=$ROOT/external/2d-gaussian-splatting ;; pgsr) R=$ROOT/external/PGSR ;; *) R="" ;; esac
  K=$M
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ -n "$R" ]; then
  conda activate uwgs-gs; export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
  cd $R; python $ROOT/scripts/bench/fps_gs.py --kind $K -m $O --repeats 3 > $O/fps.log 2>&1
fi
# ws、a2 的 FPS 已由 export_watersplatting.py 写进 <run>/test/efficiency.json
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > $O/gpu_procs_after.txt || true
echo "done eff $M"
