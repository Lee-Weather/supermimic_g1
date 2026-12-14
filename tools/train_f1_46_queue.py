"""Linux 单卡串行队列：exp_sm_f1_4.6（50k 黄金预算 + 4 条纯直立静止帧 + Cosine LR）。

示例：
  python tools/train_f1_46_queue.py                           # 默认 S46 -> SL46 (seed 17, 50k)
  python tools/train_f1_46_queue.py --groups S46 --seeds 42   # 胜出配方第二独立种子复验
  python tools/train_f1_46_queue.py --smoke-only              # 200 轮短冒烟验证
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

# 跨平台保护：Windows 下仅导入工具函数时跳过 fcntl
try:
  import fcntl
except ImportError:  # pragma: no cover
  fcntl = None

DEFAULT_GROUPS = ("S46", "SL46")
CST = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs46"
PARENT = Path("/root/F1_supermimic/logs/SuperMimic-GenCoord-F1/2026-12-11_03-08-01")
EXPECTED = {
  "actor.pt": "9d1faec2f64e3924adbe587e931bce8b2f13385ee7c0b9cc7d2ce5f0b7d1ba63",
  "world_model.pt": "edc86c0fd19284dfeb59b6fa34f19a8865765ba924111a3fa4baed018e076cc1",
}
# 4.6 跨 4 条不同片段精选的纯直立双支撑静止帧（骨盆 Pitch/Roll 均在 ±0.91° 内、腰均在 ±1.69° 内）
UPRIGHT_STAND_FRAMES = [18125, 3462, 66123, 4113]


def now() -> str:
  return datetime.now(CST).isoformat(timespec="seconds")


def record(path: Path, **data) -> None:
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(dict(time=now(), **data), indent=2, ensure_ascii=False), encoding="utf-8")
  tmp.replace(path)


def sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source: Path | None = None, dest: Path | None = None) -> Path:
  """基于 walk_pure_v0.1（103 条）追加 4 条各 6 秒的纯直立双支撑静止保持片段。"""
  source = source or (ROOT / "datasets/walk_pure_v0.1/packed")
  dest = dest or (OUT / "packed")
  dest.mkdir(parents=True, exist_ok=True)
  ends = np.load(source / "motion_ends.npy")
  assert len(ends) == 103 and ends[-1] == 71834
  frames = UPRIGHT_STAND_FRAMES
  for name in (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
  ):
    data = np.load(source / f"{name}.npy")
    extra = data[frames].repeat(300, axis=0)
    if "vel" in name:
      extra.fill(0.0)
    np.save(dest / f"{name}.npy", np.concatenate([data, extra]))
  np.save(dest / "motion_ends.npy", np.r_[ends, ends[-1] + 300 * np.arange(1, len(frames) + 1)])
  names = json.loads((source / "motion_names.json").read_text(encoding="utf-8"))
  (dest / "motion_names.json").write_text(
    json.dumps(names + [f"hold46_{i}" for i in frames]), encoding="utf-8"
  )
  (dest / "joint_names.json").write_bytes((source / "joint_names.json").read_bytes())
  return dest


def check(path: Path, steps: int) -> dict[str, str]:
  """核验最终步的三件套 SHA256、张量有限性及 Actor 确实发生更新。"""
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


def launch(group: str, steps: int, seed: int, parent: Path, dataset: Path, planned: list[str]) -> None:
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
    "exp_sm_f1_4.6_" + tag,
    "--runner.f46-group",
    group,
    "--runner.f46-parent",
    str(parent),
    "--runner.f46-seed",
    str(seed),
  ]
  env = dict(
    os.environ,
    PYTHONPATH=f"{ROOT}/supermimic/src:{ROOT}/mjlab_research/src",
    SM_MIX_MOTION="0.5",
    SM_MIX_VELOCITY="0.5",
    SM_VEL_RANGE="f1_walk",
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
  parser = argparse.ArgumentParser(description="F1 4.6 单卡串行训练队列")
  parser.add_argument("--parent", type=Path, default=PARENT)
  parser.add_argument("--groups", nargs="+", choices=DEFAULT_GROUPS, default=list(DEFAULT_GROUPS))
  parser.add_argument("--seeds", nargs="+", type=int, default=[17])
  parser.add_argument("--steps", type=int, default=50000)
  parser.add_argument("--smoke-only", action="store_true")
  args = parser.parse_args()

  os.chdir(ROOT)
  OUT.mkdir(exist_ok=True)
  if fcntl is None:
    raise RuntimeError("该队列脚本仅在 Linux 云端节点运行（依赖 fcntl 排他锁）")
  with (OUT / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      for name, digest in EXPECTED.items():
        if sha(args.parent / name) != digest:
          raise ValueError(f"父权重校验失败: {name}")
      dataset = prepare()
      steps = 200 if args.smoke_only else args.steps
      plan = [(g, sd) for sd in args.seeds for g in args.groups]
      planned_tags = [run_tag(g, sd, steps) for g, sd in plan]
      for g, sd in plan:
        launch(g, steps, sd, args.parent, dataset, planned_tags)
      os.sync()
      state = "smoke_complete" if args.smoke_only else "complete"
      record(OUT / "status.json", state=state, planned=planned_tags, seeds=args.seeds)
      print(now(), state, flush=True)
    except Exception as exc:
      record(OUT / "status.json", state="failed", error=str(exc))
      raise


if __name__ == "__main__":
  main()
