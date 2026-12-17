"""云端串行队列启动器：依次运行 6.2（低载零漂原地小跑）-> 6.2b（0.6–0.9 m/s 真实腾空慢跑）。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def acquire_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    except BlockingIOError as err:
        raise RuntimeError(f"另一个 6.2 训练队列正在运行（锁文件：{lock_path}）") from err
    f.seek(0)
    f.truncate()
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def latest_run_dir(log_root: Path, since_ts: float) -> Path | None:
    if not log_root.is_dir():
        return None
    dirs = [
        d for d in log_root.iterdir()
        if d.is_dir() and d.stat().st_mtime >= since_ts - 5.0
    ]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def verify_run(run_dir: Path | None, steps: int, log_file: Path) -> None:
    if run_dir is None:
        raise RuntimeError(f"未找到训练输出目录（查看 {log_file}）")
    expected = run_dir / f"actor_{steps:07d}.pt"
    if not expected.is_file():
        raise RuntimeError(f"缺少最终检查点 {expected}")
    text = log_file.read_text(encoding="utf-8", errors="ignore")
    if "Traceback (most recent call last):" in text:
        raise RuntimeError(f"训练日志出现 Traceback：{log_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--only", choices=("all", "62", "62b"), default="all")
    args = parser.parse_args()

    lock_f = acquire_lock(ROOT / "queue_62_62b.lock")
    state_path = ROOT / f"queue62_{args.mode}_state.json"
    steps = 80000 if args.mode == "full" else 200
    log_root = ROOT / "logs/SuperMimic-GenCoord-F1"

    jobs = []
    if args.only in ("all", "62"):
        jobs.append(("6.2", "tools/train_f1_62.py", ROOT / f"{args.mode}_62.log"))
    if args.only in ("all", "62b"):
        jobs.append(("6.2b", "tools/train_f1_62b.py", ROOT / f"{args.mode}_62b.log"))

    state = {
        "mode": args.mode,
        "seed": args.seed,
        "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "jobs": {},
    }

    def save_state() -> None:
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    save_state()
    try:
        for name, script, log_file in jobs:
            cmd = [sys.executable, "-u", script, "--seed", str(args.seed)]
            if args.mode == "full":
                cmd.append("--full")
            t0 = time.time()
            state["current"] = name
            state["jobs"][name] = {
                "status": "running",
                "cmd": cmd,
                "log": str(log_file),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            save_state()
            print(f"[QUEUE62] >>> Starting {name} ({args.mode}, {steps} updates): {' '.join(cmd)}", flush=True)
            with log_file.open("w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
            elapsed = round(time.time() - t0, 1)
            run_dir = latest_run_dir(log_root, t0)
            if proc.returncode != 0:
                state["jobs"][name].update(
                    status="failed",
                    returncode=proc.returncode,
                    elapsed_s=elapsed,
                    run_dir=str(run_dir) if run_dir else None,
                )
                save_state()
                raise SystemExit(f"[QUEUE62] {name} failed with exit code {proc.returncode}, see {log_file}")
            verify_run(run_dir, steps, log_file)
            state["jobs"][name].update(
                status="done",
                returncode=0,
                elapsed_s=elapsed,
                run_dir=str(run_dir),
                checkpoint=str(run_dir / f"actor_{steps:07d}.pt"),
            )
            save_state()
            print(f"[QUEUE62] <<< Finished {name} in {elapsed}s -> {run_dir}", flush=True)
        state["current"] = "done"
        state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_state()
        print(f"[QUEUE62] ALL JOBS COMPLETED ({args.mode})", flush=True)
    finally:
        lock_f.close()


if __name__ == "__main__":
    main()
