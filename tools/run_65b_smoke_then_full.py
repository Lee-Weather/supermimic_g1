"""云端自动运行 6.5b（基于 6.3b 80k 的 30k 温和微调）：可选等待 6.5 释放 GPU → 清理 wandb 缓存 → 200 步 GPU 冒烟 → 30k 正式微调。"""

import argparse
import json
import os
from pathlib import Path
import shutil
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


def find_latest_step_ckpt(run_dir: Path | None) -> str | None:
    if run_dir is None or not run_dir.is_dir():
        return None
    numbered = []
    for p in run_dir.glob("actor_*.pt"):
        suffix = p.stem.removeprefix("actor_")
        if suffix.isdigit():
            numbered.append((int(suffix), p))
    if numbered:
        numbered.sort(key=lambda item: item[0])
        return str(numbered[-1][1])
    plain = run_dir / "actor.pt"
    return str(plain) if plain.is_file() else None


def clean_wandb_artifacts_cache() -> dict:
    cache_dir = Path.home() / ".local/share/wandb/artifacts"
    removed = 0
    if cache_dir.is_dir():
        for child in cache_dir.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    usage = shutil.disk_usage("/")
    return {
        "cleaned_entries": removed,
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "disk_used_pct": round(usage.used * 100.0 / usage.total, 1),
    }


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
    ckpt = find_latest_step_ckpt(rdir)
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
    parser.add_argument("--wait-pid", type=int, default=0, help="可选等待的前序训练 PID")
    parser.add_argument("--seed", type=int, default=17, help="6.5b 随机种子")
    parser.add_argument("--steps", type=int, default=30000, help="正式微调总步数")
    args = parser.parse_args()

    state_path = ROOT / "run65b_state.json"
    state = {
        "pid": os.getpid(),
        "wait_pid": args.wait_pid,
        "seed": args.seed,
        "steps": args.steps,
        "phase": "waiting_prev" if args.wait_pid > 0 else "smoke_65b",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_state(state_path, state)

    while pid_alive(args.wait_pid):
        time.sleep(10)
    if args.wait_pid > 0:
        time.sleep(5)

    state["disk_before_65b"] = clean_wandb_artifacts_cache()
    state["phase"] = "smoke_65b"
    save_state(state_path, state)

    smoke_cmd = [sys.executable, "-u", "tools/train_f1_65b.py", "--seed", str(args.seed)]
    rc = run_step(smoke_cmd, ROOT / "smoke_65b.log", state, state_path, "smoke")
    if rc != 0:
        state["phase"] = "smoke_failed"
        save_state(state_path, state)
        sys.exit(rc)

    state["phase"] = "full_65b"
    save_state(state_path, state)
    full_cmd = [
        sys.executable,
        "-u",
        "tools/train_f1_65b.py",
        "--seed",
        str(args.seed),
        "--steps",
        str(args.steps),
        "--full",
    ]
    rc = run_step(full_cmd, ROOT / "full_65b.log", state, state_path, "full")
    state["disk_after_65b"] = clean_wandb_artifacts_cache()
    state["phase"] = "done" if rc == 0 else "full_failed"
    save_state(state_path, state)
    sys.exit(rc)


if __name__ == "__main__":
    main()
