#!/usr/bin/env bash
# T010：uwgs-a2 的 DA3 先验 + 介质闭式初始化。用法：bash scripts/bench/prior_t010.sh <scene> <gpu>
# 需先跑过一次 run_t010.sh（任一方法）建好数据视图的 train_list.txt；这里也会自己补建。
set -euo pipefail
SCENE=$1; GPU=$2
ROOT=/shares2/mingde/ip
source $ROOT/scripts/feedforward/env.sh
V=$UWGS_OUT/T010/data/$SCENE
mkdir -p $V
python - "$UWGS_DATA/processed/dtu_water/$SCENE" "$V" <<'PY'
import json, sys
from pathlib import Path
S, V = Path(sys.argv[1]), Path(sys.argv[2])
sp = json.loads((S / "split.json").read_text())
for n, k in [("train", "train"), ("val", "test"), ("test", "test")]:
    (V / f"{n}_list.txt").write_text("\n".join(sp[k]) + "\n")
if not (V / "images").exists():
    (V / "images").symlink_to(S / "images")
PY
cd $ROOT
CUDA_VISIBLE_DEVICES=$GPU python scripts/bench/prior_t010.py --scene $SCENE > $V/prior_t010.log 2>&1
python scripts/dir_a/fit_medium.py $V >> $V/prior_t010.log 2>&1
tail -n 3 $V/prior_t010.log
