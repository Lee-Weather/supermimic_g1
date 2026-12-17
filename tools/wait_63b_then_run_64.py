"""等待云端 6.3b (80k) 完赛释放 GPU 后，自动跑 6.4 200 步 GPU 冒烟验收并无缝启动 6.4 (80k) 正式训练。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def newest_run_dir(log_root: Path, after_ts: float) -> Path | None:
    if not log_root.is_dir():
        return None
    cands = [p for p in log_root.iterdir() if p.is_dir() and p.stat().st_mtime >= after_ts - 2.0]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def save_state(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def run_step(cmd: list[str], log_path: Path, state: dict, state_path: Path, key: str) -> int:
    t0 = time.time()
    state[key] = {
        "status": "running",
        "cmd": cmd,
        "log": str(log_path),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state_path, state)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    elapsed = round(time.time() - t0, 1)
    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    has_nan = ("NaN" in log_text) or ("loss: nan" in log_text.lower())
    rdir = newest_run_dir(ROOT / "logs/SuperMimic-GenCoord-F1", t0)
    ckpt = None
    if rdir is not None:
        pts = sorted(rdir.glob("actor_*.pt"))
        if pts:
            ckpt = str(pts[-1])
    ok = (proc.returncode == 0) and (not has_nan)
    state[key].update(
        status="done" if ok else "failed",
        returncode=proc.returncode,
        has_nan=has_nan,
        elapsed_s=elapsed,
        run_dir=str(rdir) if rdir else None,
        checkpoint=ckpt,
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    save_state(state_path, state)
    return 0 if ok else (proc.returncode or 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17, help="6.4 训练随机种子")
    parser.add_argument("--wait-state", type=Path, default=ROOT / "run63b_state.json", help="6.3b 接力状态文件")
    parser.add_argument("--poll-s", type=int, default=10, help="轮询间隔秒数")
    args = parser.parse_args()

    state_path = ROOT / "run64_state.json"
    state = {
        "pid": os.getpid(),
        "seed": args.seed,
        "phase": "waiting_63b",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state_path, state)

    # 1. 等待 6.3b 完赛并彻底释放 GPU
    while True:
        if not args.wait_state.is_file():
            break
        try:
            q = json.loads(args.wait_state.read_text(encoding="utf-8"))
        except Exception:
            time.sleep(args.poll_s)
            continue
        qpid = int(q.get("pid", 0) or 0)
        if q.get("phase") in ("done", "full_failed", "smoke_failed") and not pid_alive(qpid):
            state["63b_phase"] = q.get("phase")
            state["63b_checkpoint"] = q.get("full", {}).get("checkpoint")
            break
        time.sleep(args.poll_s)

    time.sleep(5)

    # 2. 先跑 6.4 200 步 GPU 冒烟验收
    state["phase"] = "smoke_64"
    save_state(state_path, state)
    smoke_cmd = [sys.executable, "-u", "tools/train_f1_64.py", "--seed", str(args.seed)]
    rc = run_step(smoke_cmd, ROOT / "smoke_64.log", state, state_path, "smoke")
    if rc != 0:
        state["phase"] = "smoke_failed"
        save_state(state_path, state)
        sys.exit(rc)

    # 3. 冒烟通过，立即无缝启动 6.4 (80k) 正式训练
    state["phase"] = "full_64"
    save_state(state_path, state)
    full_cmd = [sys.executable, "-u", "tools/train_f1_64.py", "--seed", str(args.seed), "--full"]
    rc = run_step(full_cmd, ROOT / "full_64.log", state, state_path, "full")
    state["phase"] = "done" if rc == 0 else "full_failed"
    save_state(state_path, state)
    sys.exit(rc)


if __name__ == "__main__":
    main()
