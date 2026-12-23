#!/usr/bin/env python3
"""通用 GPU 任务排队：命令文件每行一条，{gpu} 处填卡号。只在“没有其他用户进程、也没有本队列任务”的卡上启动，
其他用户占卡时不启动、每 60 秒重查，绝不打断别人的进程（AGENTS.md 共用服务器规则）。

    python scripts/baselines/gpu_chain.py --cmds cmds.txt --gpus 2,3 --log <目录>
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dir_a"))
from job_queue import foreign_procs  # noqa: E402


def n_procs(gpu: int) -> int:
    uuid = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.split()
    return rows.count(uuid)


def any_procs(gpu: int) -> bool:
    return n_procs(gpu) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmds", required=True)
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--log", required=True)
    ap.add_argument("--also-busy-if-own", action="store_true",
                    help="卡上有本用户其他进程（不属于本队列）时也视为占用")
    ap.add_argument("--max-per-gpu", type=int, default=0,
                    help="大于 0 时：卡上计算进程数（都是本用户的）少于该值才启动，可让一张卡同时跑多个任务")
    a = ap.parse_args()
    if not set(a.gpus.split(",")) <= {"2", "3"}:   # 用户 2026-12-23：本项目只用 GPU 2、3，0、1 留给其他人
        ap.error("本项目只允许使用 GPU 2 和 3")
    log = Path(a.log); log.mkdir(parents=True, exist_ok=True)
    cmds = [l.strip() for l in open(a.cmds) if l.strip() and not l.startswith("#")]
    gpus = [int(g) for g in a.gpus.split(",")]
    running = {}  # gpu -> Popen
    busy_noted = set()
    while cmds or running:
        for g, p in list(running.items()):
            if p.poll() is not None:
                print(f"[{time.strftime('%H:%M')}] gpu{g} 结束 rc={p.returncode}: {p.args}", flush=True)
                del running[g]
        for g in gpus:
            if not cmds or g in running:
                continue
            fp = foreign_procs(g)
            if fp:
                if g not in busy_noted:
                    with open(log / "gpu_busy.log", "a") as f:
                        f.write(f"{time.strftime('%F %T')} gpu{g} 被占用：{fp}\n")
                    busy_noted.add(g)
                continue
            busy_noted.discard(g)
            if a.max_per_gpu > 0:
                if n_procs(g) >= a.max_per_gpu:
                    continue
            elif a.also_busy_if_own and any_procs(g):
                continue
            c = cmds.pop(0).replace("{gpu}", str(g))
            print(f"[{time.strftime('%H:%M')}] gpu{g} 启动: {c}", flush=True)
            running[g] = subprocess.Popen(c, shell=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
