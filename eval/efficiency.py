"""效率指标：训练时间、峰值显存、渲染 FPS、高斯数量。定义见 docs/metrics.md 第 4 节。

三种用法：

1. 在自己的训练代码里包一层上下文管理器：

    from eval.efficiency import track_training, save_efficiency
    with track_training() as eff:
        train(...)                     # 只包优化循环，不含数据预处理
    save_efficiency(out_dir, **eff)    # 写入 <out_dir>/efficiency.json

2. 不改第三方代码，用启动器在同一进程里运行训练脚本（峰值显存按定义取 torch.cuda.max_memory_allocated）：

    python -m eval.efficiency track --out <方法输出目录> -- train.py -s ... -m ...
    python -m eval.efficiency track --out <方法输出目录> --module nerfstudio.scripts.train -- water-splatting ...

   注意：这样记的时间包含数据加载和训练中途的评测，比纯优化时间略长，报告中注明。

3. 渲染 FPS：

    fps = measure_fps(lambda view: render(view), test_views)   # 预热 10 帧后计时

高斯数量可以用 count_gaussians(path) 从 3DGS 系的 point_cloud.ply 或 nerfstudio 的 .ckpt 读出。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import runpy
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

import torch

EFF_FILE = "efficiency.json"


# ---------------------------------------------------------------- 训练时间与峰值显存


@contextlib.contextmanager
def track_training(device: int | None = None):
    """记录墙钟时间（分钟）与峰值显存（GB）。退出时把结果写进 yield 出的 dict。"""
    res: dict = {}
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    try:
        yield res
    finally:
        if cuda:
            torch.cuda.synchronize(device)
        res["train_min"] = (time.perf_counter() - t0) / 60.0
        if cuda:
            res["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 3


def timed(fn: Callable) -> Callable:
    """装饰器版本：被装饰函数的返回值变为 (原返回值, 效率 dict)。"""
    def wrapper(*args, **kwargs):
        with track_training() as eff:
            out = fn(*args, **kwargs)
        return out, eff
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


# ---------------------------------------------------------------- 渲染 FPS


@torch.no_grad()
def measure_fps(render_fn: Callable, views: Iterable, warmup: int = 10, repeats: int = 1) -> float:
    """测量平均渲染帧率。

    render_fn(view) 渲染一个视角（返回值不使用）；先循环渲染 warmup 帧预热，
    再把所有 views 渲染 repeats 遍计时，计时前后做 cuda 同步。
    """
    views = list(views)
    if not views:
        raise ValueError("views 为空")
    cuda = torch.cuda.is_available()
    for i in range(warmup):
        render_fn(views[i % len(views)])
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    for _ in range(repeats):
        for v in views:
            render_fn(v)
            n += 1
    if cuda:
        torch.cuda.synchronize()
    return n / (time.perf_counter() - t0)


# ---------------------------------------------------------------- 高斯数量


def count_gaussians(path: str | Path) -> int:
    """从 .ply（读 vertex 数）或 nerfstudio 的 .ckpt（读 means 的行数）得到高斯数量。"""
    path = Path(path)
    if path.suffix == ".ply":
        with open(path, "rb") as f:
            for raw in f:
                line = raw.decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex"):
                    return int(line.split()[-1])
                if line == "end_header":
                    break
        raise ValueError(f"{path} 的 ply 头里没有 element vertex")
    if path.suffix == ".ckpt":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck.get("pipeline", ck)
        keys = [k for k in sd if k.endswith("means") or k.endswith("gauss_params.means")]
        if not keys:
            raise KeyError(f"{path} 里找不到 means 参数，现有键示例：{list(sd)[:10]}")
        return int(sd[keys[0]].shape[0])
    raise ValueError(f"不支持的文件类型：{path}")


def latest_file(d: str | Path, pattern: str) -> Path | None:
    """目录下按自然顺序最后一个匹配文件（如最后一次保存的 checkpoint）。"""
    import re
    files = list(Path(d).rglob(pattern))
    if not files:
        return None
    def key(p):
        nums = re.findall(r"\d+", p.as_posix())
        return [int(x) for x in nums]
    return sorted(files, key=key)[-1]


# ---------------------------------------------------------------- 读写 efficiency.json


def save_efficiency(out_dir: str | Path, **fields) -> dict:
    """把字段合并写入 <out_dir>/efficiency.json（已有的字段保留，同名覆盖）。"""
    p = Path(out_dir) / EFF_FILE
    data = json.loads(p.read_text()) if p.exists() else {}
    data.update({k: v for k, v in fields.items() if v is not None})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return data


def load_efficiency(out_dir: str | Path) -> dict:
    p = Path(out_dir) / EFF_FILE
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------- 命令行：同进程启动训练脚本


def _track_cli(a, rest: list[str]):
    if not rest:
        raise SystemExit("用法：python -m eval.efficiency track --out DIR -- script.py [参数...]")
    if a.module:
        argv = [a.module, *rest]
    else:
        argv = rest
    old_argv, old_path = sys.argv, list(sys.path)
    sys.argv = argv
    if not a.module:
        sys.path.insert(0, str(Path(rest[0]).resolve().parent))
    status = 0
    try:
        with track_training() as eff:
            try:
                if a.module:
                    runpy.run_module(a.module, run_name="__main__", alter_sys=True)
                else:
                    runpy.run_path(rest[0], run_name="__main__")
            except SystemExit as e:  # 训练脚本常以 sys.exit 结束
                status = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
    eff["tracked_by"] = "eval.efficiency track（含数据加载与训练中评测）"
    eff["track_cmd"] = " ".join(([f"-m {a.module}"] if a.module else []) + rest)
    if status == 0:
        save_efficiency(a.out, **eff)
        print(f"[efficiency] train_min={eff['train_min']:.2f} peak_mem_gb={eff.get('peak_mem_gb', float('nan')):.2f} -> {Path(a.out) / EFF_FILE}")
    else:
        print(f"[efficiency] 训练脚本以状态 {status} 退出，未写入 {EFF_FILE}")
    sys.exit(status)


def main():
    argv = sys.argv[1:]
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description="效率指标工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("track", help="同进程运行训练脚本，记录训练时间和峰值显存")
    t.add_argument("--out", required=True, help="方法输出目录，写入 efficiency.json")
    t.add_argument("--module", default=None, help="以模块方式运行（如 nerfstudio.scripts.train）")
    c = sub.add_parser("count", help="从 ply 或 ckpt 读高斯数量，可选写入 efficiency.json")
    c.add_argument("path")
    c.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "track":
        _track_cli(a, rest)
    elif a.cmd == "count":
        n = count_gaussians(a.path)
        print(n)
        if a.out:
            save_efficiency(a.out, num_gaussians=n)


if __name__ == "__main__":
    main()
