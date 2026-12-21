#!/usr/bin/env bash
# T010：DTU-Water 上训练一个方法并完成全部评测。
#   用法：bash scripts/bench/run_t010b.sh <3dgs|2dgs|pgsr|ws|a2...> <scan24_L2> <gpu> [seed]
# run_t010b.sh 是 run_t010.sh 的副本（原脚本有任务在跑，不能原地改），多了 a2 变体：
#   a2 = 介质初始化 + 透射率加权 + λ 0.3（T008 推荐），位姿优化关闭（真值位姿）；a2[m][u|c|t|ct][L<λ>][D<千步>] 命名同 scripts/dir_a/train.sh。
# 输出 $UWGS_OUT/T010/<scene>/<method>[_seedN]/：train/（训练视角深度、统一 TSDF 网格）、test/（测试视角渲染图与深度）、
#   metrics.json（渲染 + 深度 + 几何）、efficiency.json。
# 数据视图 $UWGS_OUT/T010/data/<scene>/：images -> processed/dtu_water/<scene>/images；sparse/0 与平铺文件（PGSR 读平铺）；
#   不放 split.json（PGSR 按无扩展名匹配会得到空训练集），--eval 回落到按文件名排序 i % 8 == 0，与 dtu_water 的 split.json 相同。
#   nerfstudio 用 train_list.txt / test_list.txt；images_2 为 2 倍 BOX 下采样（与 SOTRUE 做法相同）。
# 分辨率：全部 2 倍下采样（777×581），与 T005 的 DTU 设置相同。
# 注意：本脚本运行期间不要原地修改（bash 边跑边读）。
set -euo pipefail
M=$1; SCENE=$2; GPU=$3; SEED=${4:-0}
ROOT=/shares2/mingde/ip
: "${UWGS_DATA:=$ROOT/data}"; : "${UWGS_OUT:=$ROOT/outputs}"
S=$UWGS_DATA/processed/dtu_water/$SCENE
V=$UWGS_OUT/T010/data/$SCENE
O=$UWGS_OUT/T010/$SCENE/$M; [ "$SEED" != 0 ] && O=${O}_seed$SEED
mkdir -p $O $V/sparse
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate uwgs-gs
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 PYTHONPATH=$ROOT LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
# 数据视图
ln -sfn $S/images $V/images
ln -sfn $(readlink -f $S/sparse)/0 $V/sparse/0
for f in $(readlink -f $S/sparse)/0/*; do ln -sfn $f $V/sparse/$(basename $f); done
python - "$S" "$V" <<'PY'
import json, sys
from pathlib import Path
from PIL import Image
S, V = Path(sys.argv[1]), Path(sys.argv[2])
sp = json.loads((S / "split.json").read_text())
for n, k in [("train", "train"), ("val", "test"), ("test", "test")]:
    (V / f"{n}_list.txt").write_text("\n".join(sp[k]) + "\n")
d = V / "images_2"; d.mkdir(exist_ok=True)
for p in sorted((S / "images").glob("*.png")):
    if not (d / p.name).exists():
        im = Image.open(p).convert("RGB"); im.resize((im.width // 2, im.height // 2), Image.BOX).save(d / p.name)
PY
PORT=$((6500 + GPU * 53 + SEED * 7 + RANDOM % 40))
case $M in
  3dgs) R=$ROOT/external/gaussian-splatting
        TRAIN="train.py -s $V -m $O --eval -r 2 --port $PORT --test_iterations -1 --disable_viewer" ;;
  2dgs) R=$ROOT/external/2d-gaussian-splatting
        TRAIN="train.py -s $V -m $O --eval -r 2 --port $PORT --test_iterations -1 --depth_ratio 1.0 --lambda_dist 1000 --quiet" ;;
  pgsr) R=$ROOT/external/PGSR
        TRAIN="train.py -s $V -m $O --eval -r 2 --port $PORT --ncc_scale 0.5 --quiet" ;;
  ws|a2*) R=$ROOT/external/water-splatting ;;
  *) echo "unknown $M"; exit 1 ;;
esac
if [ ! -f $O/efficiency.json ] || ! grep -q train_min $O/efficiency.json; then
  if [ "$M" = ws ] || [[ $M == a2* ]]; then
    conda activate uwgs-ws
    export PYTHONPATH=$ROOT
    if [ "$M" = ws ]; then NSM=water-splatting; X=""
    else
      NSM=uwgs-a2
      MM=$M; [ "$M" = a2 ] && MM=a2mtL0p3
      if [[ $MM =~ ^a2(m?)(u|c|t|ct)?(L([0-9p]+))?(D([0-9]+))?$ ]]; then
        X=""
        [ -n "${BASH_REMATCH[1]}" ] && X="$X --pipeline.model.medium-init True"
        case "${BASH_REMATCH[2]}" in u) W=uniform ;; c) W=conf ;; t) W=trans ;; ct) W=conf_trans ;; *) W=none ;; esac
        X="$X --pipeline.model.depth-weight $W"
        [ -n "${BASH_REMATCH[4]}" ] && X="$X --pipeline.model.depth-lambda ${BASH_REMATCH[4]//p/.}"
        [ -n "${BASH_REMATCH[6]}" ] && X="$X --pipeline.model.depth-decay-steps ${BASH_REMATCH[6]}000"
      else echo "bad a2 method $M"; exit 1; fi
      # DTU-Water 用真值位姿：关掉 uwgs-a 的训练视角位姿优化。开着时训练位姿会漂，测试视角直接用真值位姿渲染就对不齐
      # （scan24_L2 上开着为 27.9 dB，WaterSplatting 32.9 dB）。T007 的 TTPO 是给估计位姿用的，这里不需要。
      X="$X --pipeline.model.camera-optimizer.mode off"
      [ -d $V/prior/depth ] || { echo "缺 DA3 先验：先跑 scripts/bench/prior_t010.sh $SCENE $GPU"; exit 1; }
    fi
    cd $R
    python -m eval.efficiency track --out $O --module nerfstudio.scripts.train -- $NSM \
      --vis tensorboard --machine.seed $SEED --output-dir $O/ns --experiment-name $SCENE --timestamp seed$SEED $X \
      colmap --downscale-factor 2 --colmap-path sparse/0 --images-path images --data $V > $O/train.log 2>&1
  else
    cd $R
    python -m eval.efficiency track --out $O -- $TRAIN > $O/train.log 2>&1
  fi
fi
# 导出
if [ "$M" = ws ] || [[ $M == a2* ]]; then
  conda activate uwgs-ws; export PYTHONPATH=$ROOT
  cd $ROOT/external/water-splatting
  CFG=$(ls $O/ns/$SCENE/*/seed$SEED/config.yml)
  python $ROOT/scripts/baselines/export_watersplatting.py --config $CFG --out $O/test > $O/export.log 2>&1
  python $ROOT/scripts/baselines/export_watersplatting.py --config $CFG --out $O/train --split train >> $O/export.log 2>&1
  conda activate uwgs-gs; export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
else
  cd $R
  python $ROOT/scripts/bench/export_gs.py --kind $M -m $O --split test --out $O/test > $O/export.log 2>&1
  python $ROOT/scripts/bench/export_gs.py --kind $M -m $O --split train --out $O/train >> $O/export.log 2>&1
  if [ "$M" != 3dgs ]; then   # 方法自带网格（参照；主表用统一 TSDF）
    if [ "$M" = 2dgs ]; then
      python render.py -m $O --skip_train --skip_test --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0 > $O/render_mesh.log 2>&1 || true
    else
      python render.py -m $O --skip_test --num_cluster 1 --voxel_size 0.002 --max_depth 5.0 > $O/render_mesh.log 2>&1 || true
    fi
  fi
fi
cd $ROOT
python - $O <<'PY'
import json, sys
from pathlib import Path
o = Path(sys.argv[1]); e = {}
for p in [o / "efficiency.json", o / "test" / "efficiency.json"]:
    if p.exists():
        e.update(json.loads(p.read_text()))
(o / "test").mkdir(exist_ok=True); (o / "test" / "efficiency.json").write_text(json.dumps(e, indent=2, ensure_ascii=False))
PY
python -m eval.run_eval --task T010 --dataset dtu_water --scene $SCENE --method $M --seed $SEED --pred $O/test --gt $S \
  --resize-gt area --out $O/metrics.json > $O/run_eval.log 2>&1
python scripts/bench/eval_t010.py --run $O --scene $S > $O/eval_t010.log 2>&1
echo "done $M $SCENE seed$SEED"
