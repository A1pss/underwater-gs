#!/usr/bin/env bash
# T005：只做 DTU 网格评测（自带 DTUeval 脚本 + 统一 eval/mesh_metrics.py）。用法：bash scripts/baselines/eval_t005_dtu.sh <2dgs|pgsr> <scan_id> <gpu>
set -euo pipefail
M=$1; S=$2; GPU=$3
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
O=$UWGS_OUT/T005/dtu/$M/scan$S
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
if [ "$M" = 2dgs ]; then MESH=$O/train/ours_30000/fuse_post.ply; R=$ROOT/external/2d-gaussian-splatting; else MESH=$O/mesh/tsdf_fusion_post.ply; R=$ROOT/external/PGSR; fi
cd $R
python scripts/eval_dtu/evaluate_single_scene.py --input_mesh $MESH --scan_id $S --output_dir $O/eval_official \
  --mask_dir $UWGS_OUT/T005/data --DTU $UWGS_OUT/T005/dtu_official > $O/eval_official.log 2>&1
cd $ROOT
python -m eval.mesh_metrics --dtu --pred $MESH --scan-dir $UWGS_DATA/processed/dtu/scan$S --out $O/mesh_metrics.json > $O/mesh_metrics.log 2>&1
echo "$M scan$S official: $(tail -n 1 $O/eval_official.log)  ours: $(python -c "import json;m=json.load(open('$O/mesh_metrics.json'));print(round(m['chamfer_acc'],4),round(m['chamfer_comp'],4),round(m['chamfer'],4))")"
