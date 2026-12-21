#!/usr/bin/env bash
# T005：DTU 上训练 2DGS / PGSR，提网格，用各自仓库自带的 DTU 脚本算 Chamfer（作者默认设置）。
#   用法：bash scripts/baselines/run_t005_dtu.sh <2dgs|pgsr> <scan_id> <gpu>
# 数据视图 $UWGS_OUT/T005/data/scan<id>/：images、mask、cameras.npz 软链接；sparse/ 下既有 0/ 也有平铺的文件
#   （PGSR 的 run_dtu.py 会把 sparse/0/* 拷到 sparse/，这里用软链接代替，避免改动 data/processed）。
# 官方真值布局 $UWGS_OUT/T005/dtu_official/{ObsMask/ObsMask<id>_10.mat, ObsMask/Plane<id>.mat, Points/stl/stl<id>_total.ply}
# 输出 $UWGS_OUT/T005/dtu/<method>/scan<id>/
set -euo pipefail
M=$1; S=$2; GPU=$3
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
SRC=$UWGS_DATA/processed/dtu/scan$S
D=$UWGS_OUT/T005/data/scan$S
GT=$UWGS_OUT/T005/dtu_official
mkdir -p $D/sparse $GT/ObsMask $GT/Points/stl
for f in images mask cameras.npz; do ln -sfn $SRC/$f $D/$f; done
ln -sfn $SRC/sparse/0 $D/sparse/0
for f in $SRC/sparse/0/*; do ln -sfn $f $D/sparse/$(basename $f); done
P3=$(printf "%03d" $S)
ln -sfn $SRC/gt/ObsMask${S}_10.mat $GT/ObsMask/ObsMask${S}_10.mat
ln -sfn $SRC/gt/Plane${S}.mat $GT/ObsMask/Plane${S}.mat
ln -sfn $SRC/gt/stl${P3}_total.ply $GT/Points/stl/stl${P3}_total.ply
O=$UWGS_OUT/T005/dtu/$M/scan$S
mkdir -p $O
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
if [ "$M" = 2dgs ]; then
  cd $ROOT/external/2d-gaussian-splatting
  # 与 scripts/dtu_eval.py 相同的参数
  python -m eval.efficiency track --out $O -- train.py -s $D -m $O --port $((6100 + GPU * 37 + S % 30)) --quiet --test_iterations -1 --depth_ratio 1.0 -r 2 --lambda_dist 1000 > $O/train.log 2>&1
  python render.py --iteration 30000 -s $D -m $O --quiet --skip_train --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0 > $O/render.log 2>&1
  MESH=$O/train/ours_30000/fuse_post.ply
else
  cd $ROOT/external/PGSR
  # 与 scripts/run_dtu.py 相同的参数
  python -m eval.efficiency track --out $O -- train.py -s $D -m $O --port $((6100 + GPU * 37 + S % 30)) --quiet -r2 --ncc_scale 0.5 > $O/train.log 2>&1
  python render.py -m $O --quiet --num_cluster 1 --voxel_size 0.002 --max_depth 5.0 > $O/render.log 2>&1
  MESH=$O/mesh/tsdf_fusion_post.ply
fi
python scripts/eval_dtu/evaluate_single_scene.py --input_mesh $MESH --scan_id $S --output_dir $O/eval_official \
  --mask_dir $UWGS_OUT/T005/data --DTU $GT > $O/eval_official.log 2>&1
echo "done $M scan$S"; tail -3 $O/eval_official.log
