"""T003：以指定种子运行原版 3DGS 的 train.py，不改第三方代码。

3DGS 的 safe_state() 把随机种子写死为 0。这里先把 utils.general_utils.safe_state 换成按 UWGS_SEED 设种子的版本，
再用 runpy 执行 train.py（train.py 里 `from utils.general_utils import safe_state` 会拿到替换后的函数）。
    cd external/gaussian-splatting && UWGS_SEED=1 python seeded_3dgs_train.py <train.py 的参数>
"""
import os
import random
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import utils.general_utils as gu  # noqa: E402

_orig = gu.safe_state
SEED = int(os.environ.get("UWGS_SEED", "0"))


def safe_state(silent):
    _orig(silent)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


gu.safe_state = safe_state
sys.argv = ["train.py", *sys.argv[1:]]
runpy.run_path("train.py", run_name="__main__")
