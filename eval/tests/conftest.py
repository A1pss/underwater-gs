import sys
from pathlib import Path

# 让 `pytest eval/tests` 在仓库根目录直接能 import eval
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
