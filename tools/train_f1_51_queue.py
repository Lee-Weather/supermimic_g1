"""Linux 单卡串行队列：exp_sm_f1_5.1（R51 高腾空跑步单版本，SM_MIX_MOTION=0.5 / SM_MIX_VELOCITY=0.5，80k）。

示例：
  python tools/train_f1_51_queue.py --smoke-only          # 200 轮 GPU 冒烟验证全链路
  python tools/train_f1_51_queue.py                       # 正式运行 R51 (seed 17, 80k)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

try:
  import fcntl
except ImportError:  # pragma: no cover
  fcntl = None

DEFAULT_GROUPS = ("R51",)
CST = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs51"
# 复用云端 4.6 完赛的 SL46-40k 黄金检查点作为 5.1 无损底座（避开 5.0 贴地局部最优）
PARENT = Path("/root/f1_46_20261214/logs/SuperMimic-GenCoord-F1/2026-12-14_03-21-41")
PARENT_STEP = 40000
EXPECTED_ACTOR_40K_PREFIX = "732f871b218f"
DEFAULT_DATASET = ROOT / "datasets/walk_run_v0.1/packed"


def now() -> str:
  return datetime.now(CST).isoformat(timespec="seconds")


def record(path: Path, **data) -> None:
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(dict(time=now(), **data), indent=2, ensure_ascii=False), encoding="utf-8")
  tmp.replace(path)


def sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_dataset(dataset: Path) -> Path:
  """核验 walk_run_v0.1/packed 与配套 manifest.json 完整（供 5.1 高腾空先验乘子读取）。"""
  if not (dataset / "motion_ends.npy").exists():
    raise FileNotFoundError(f"未找到实验五数据集: {dataset}，请先同步 datasets/walk_run_v0.1/packed")
  if not (dataset.parent / "manifest.json").exists():
    raise FileNotFoundError(f"未找到数据集 manifest.json: {dataset.parent / 'manifest.json'}")
  ends = np.load(dataset / "motion_ends.npy")
  if len(ends) != 168 or int(ends[-1]) != 87480:
    raise ValueError(f"walk_run_v0.1 规模异常: clips={len(ends)}, frames={int(ends[-1])} (期望 168 / 87480)")
  return dataset


def verify_parent(parent: Path, step: int) -> None:
  """核验 SL46-40k 父模型两件套完整，并检查 actor_0040000.pt SHA256 前缀。"""
  actor_p = parent / (f"actor_{step:07d}.pt" if step > 0 else "actor.pt")
  wm_p = parent / (f"world_model_{step:07d}.pt" if step > 0 else "world_model.pt")
  for p in (actor_p, wm_p):
    if not p.exists():
      raise FileNotFoundError(f"父模型检查点缺失: {p}")
  if step == PARENT_STEP:
    digest = sha(actor_p)
    if not digest.startswith(EXPECTED_ACTOR_40K_PREFIX):
      raise ValueError(
        f"SL46-40k actor SHA256 不匹配: got {digest[:12]}, expect {EXPECTED_ACTOR_40K_PREFIX}"
      )


def check(path: Path, steps: int) -> dict[str, str]:
  """核验最终步三件套 SHA256、张量有限性及 Actor 权重确实更新。"""
  import torch

  hashes: dict[str, str] = {}
  for name in ("actor", "world_model", "critic"):
    p = path / f"{name}_{steps:07d}.pt"
    hashes[name] = sha(p)
    assert hashes[name] == sha(path / f"{name}.pt")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    tensors = list(torch.utils._pytree.tree_leaves(obj))
    if not tensors or not all(torch.isfinite(t).all() for t in tensors):
      raise ValueError(f"检查点含非有限数值: {p}")
    if name == "actor":
      initial = torch.load(path / "actor_initial.pt", map_location="cpu", weights_only=True)
      if not any(
        not torch.equal(initial[k], v)
        for k, v in obj.items()
        if k.startswith("decoder.") and v.ndim == 2
      ):
        raise ValueError("Actor 权重未发生更新")
  return hashes


def run_tag(group: str, seed: int, steps: int) -> str:
  prefix = "smoke_" if steps == 200 else ""
  return f"{prefix}{group}_s{seed}"


def launch(
  group: str,
  steps: int,
  seed: int,
  parent: Path,
  parent_step: int,
  dataset: Path,
  planned: list[str],
) -> None:
  tag = run_tag(group, seed, steps)
  marker = OUT / f"{tag}.done.json"
  if marker.exists():
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["steps"] == steps and data["seed"] == seed
    assert data["sha256"] == check(Path(data["directory"]), steps)
    print(now(), "已验证完成，跳过", tag, flush=True)
    return
  log = OUT / f"{tag}_{int(time.time())}.log"
  command = [
    sys.executable,
    "-u",
    "supermimic/src/supermimic/scripts/train.py",
    "SuperMimic-GenCoord-F1",
    "--num-envs",
    "1024",
    "--motion-file",
    str(dataset),
    "--runner.max-iterations",
    str(steps),
    "--runner.save-interval",
    "5000",
    "--runner.headless",
    "True",
    "--runner.actor-obs",
    "proprio",
    "--runner.history-length",
    "5",
    "--runner.run-name",
    "exp_sm_f1_5.1_" + tag,
    "--runner.f51-group",
    group,
    "--runner.f51-parent",
    str(parent),
    "--runner.f51-parent-step",
    str(parent_step),
    "--runner.f51-seed",
    str(seed),
  ]
  # 严格按约定保持多任务配比 50/50（SM_MIX_MOTION=0.5, SM_MIX_VELOCITY=0.5）
  env = dict(
    os.environ,
    PYTHONPATH=f"{ROOT}/supermimic/src:{ROOT}/mjlab_research/src",
    SM_MIX_MOTION="0.5",
    SM_MIX_VELOCITY="0.5",
    SM_VEL_RANGE="f1_run",
    WANDB_MODE="offline",
    PYTHONUNBUFFERED="1",
    PYTHONHASHSEED=str(seed),
  )
  print(now(), "START", tag, log, flush=True)
  with log.open("x", encoding="utf-8") as out:
    proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT)
    record(
      OUT / "status.json",
      state="running",
      group=tag,
      planned=planned,
      seed=seed,
      steps=steps,
      log=str(log),
      pid=proc.pid,
      command=command,
    )
    rc = proc.wait()
  if rc:
    raise RuntimeError(f"{tag} 异常退出 rc={rc}，请检查 {log}")
  with log.open(encoding="utf-8", errors="replace") as f:
    directory = ROOT / next(
      line.split("Logging to ", 1)[1].strip() for line in f if "[INFO] Logging to " in line
    )
  hashes = check(directory, steps)
  record(
    marker,
    group=tag,
    seed=seed,
    steps=steps,
    directory=str(directory),
    log=str(log),
    sha256=hashes,
  )
  print(now(), "DONE", tag, directory, flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description="F1 5.1 高腾空跑步单版本串行训练队列")
  parser.add_argument("--parent", type=Path, default=PARENT)
  parser.add_argument("--parent-step", type=int, default=PARENT_STEP)
  parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
  parser.add_argument("--groups", nargs="+", choices=DEFAULT_GROUPS, default=list(DEFAULT_GROUPS))
  parser.add_argument("--seeds", nargs="+", type=int, default=[17])
  parser.add_argument("--steps", type=int, default=80000)
  parser.add_argument("--smoke-only", action="store_true")
  args = parser.parse_args()

  os.chdir(ROOT)
  OUT.mkdir(exist_ok=True)
  if fcntl is None:
    raise RuntimeError("该队列脚本仅在 Linux 云端节点运行（依赖 fcntl 排他锁）")
  with (OUT / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      verify_parent(args.parent, args.parent_step)
      dataset = verify_dataset(args.dataset)
      steps = 200 if args.smoke_only else args.steps
      plan = [(g, sd) for sd in args.seeds for g in args.groups]
      planned_tags = [run_tag(g, sd, steps) for g, sd in plan]
      for g, sd in plan:
        launch(g, steps, sd, args.parent, args.parent_step, dataset, planned_tags)
      os.sync()
      state = "smoke_complete" if args.smoke_only else "complete"
      record(OUT / "status.json", state=state, planned=planned_tags, seeds=args.seeds)
      print(now(), state, flush=True)
    except Exception as exc:
      record(OUT / "status.json", state="failed", error=str(exc))
      raise


if __name__ == "__main__":
  main()
