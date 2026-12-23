#!/usr/bin/env python3
"""T007：多卡任务队列。每块卡一个工作线程，依次取任务执行（train.sh 后接 post.sh）。

共用服务器规则（AGENTS.md）：每个任务启动前检查该卡上有没有其他用户的进程；有就不在这块卡上启动，
写一行到 <log 目录>/gpu_busy.log 并每 60 秒重查，绝不打断别人的进程。

    python scripts/dir_a/job_queue.py --jobs jobs.txt --gpus 2,3 --log $UWGS_OUT/T007/queue
jobs.txt 每行：<method> <dataset> <scene> <init> [seed]；已完成（direct/metrics.json 与 ttpo/metrics.json 都在）的跳过；\n已训练完（有最终 checkpoint）但没评测的只做评测。
"""
import argparse
import getpass
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("UWGS_OUT", REPO / "outputs"))
ME = getpass.getuser()


def foreign_procs(gpu: int):
    """该卡上属于其他用户的计算进程 [(pid, user)]。"""
    uuid = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    out = []
    for r in rows:
        pid, u = [x.strip() for x in r.split(",")]
        if u != uuid:
            continue
        user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if user and user != ME:
            out.append((pid, user))
    return out


def run_name(m, ds, sc, init, seed):
    return f"{m}_{init}" + (f"_seed{seed}" if seed else "")


def worker(gpu, q, log):
    while True:
        try:
            job = q.get_nowait()
        except queue.Empty:
            return
        m, ds, sc, init, seed = job
        while True:
            f = foreign_procs(gpu)
            if not f:
                break
            with open(log / "gpu_busy.log", "a") as fh:
                fh.write(f"{time.strftime('%F %T')} GPU{gpu} 被占用 {f}，暂停在这块卡上启动\n")
            time.sleep(60)
        name = run_name(m, ds, sc, init, seed)
        d = OUT / "T007" / ds / sc / name
        if (d / "direct" / "metrics.json").exists() and (d / "ttpo" / "metrics.json").exists():
            continue
        t0 = time.time()
        trained = any(d.glob(f"ns/{sc}/*/seed{seed}/nerfstudio_models/step-000014999.ckpt"))
        cmd = ("" if trained else f"bash {REPO}/scripts/dir_a/train.sh {m} {ds} {sc} {init} {gpu} {seed} && ") + \
              f"bash {REPO}/scripts/dir_a/post.sh {ds} {sc} {name} {gpu}"
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
        with open(log / "queue.log", "a") as fh:
            fh.write(f"{time.strftime('%F %T')} GPU{gpu} {'ok' if r.returncode == 0 else 'FAILED'} "
                     f"{ds}/{sc}/{name} {(time.time() - t0) / 60:.1f} min\n")
            if r.returncode:
                fh.write(r.stdout[-500:] + r.stderr[-1500:] + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpus", default="2,3")
    ap.add_argument("--log", default=str(OUT / "T007" / "queue"))
    a = ap.parse_args()
    if not set(a.gpus.split(",")) <= {"2", "3"}:   # 用户 2026-12-23：本项目只用 GPU 2、3，0、1 留给其他人
        ap.error("本项目只允许使用 GPU 2 和 3")
    log = Path(a.log)
    log.mkdir(parents=True, exist_ok=True)
    q = queue.Queue()
    for line in Path(a.jobs).read_text().splitlines():
        v = line.split()
        if not v or v[0].startswith("#"):
            continue
        q.put((v[0], v[1], v[2], v[3], int(v[4]) if len(v) > 4 else 0))
    ts = [threading.Thread(target=worker, args=(int(g), q, log)) for g in a.gpus.split(",")]
    for t in ts:
        t.start()
        time.sleep(20)  # 错开启动，避免同时读权重/数据
    for t in ts:
        t.join()
    with open(log / "queue.log", "a") as fh:
        fh.write(f"{time.strftime('%F %T')} ALL DONE {a.jobs}\n")


if __name__ == "__main__":
    main()
