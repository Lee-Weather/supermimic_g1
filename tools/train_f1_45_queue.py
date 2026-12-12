"""Linux single-GPU queue for F1 4.5. Run from the experiment checkout."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

GROUPS = ("W0", "WS", "WL", "WSL")
CST = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs45"
PARENT = Path("/root/F1_supermimic/logs/SuperMimic-GenCoord-F1/2026-12-11_03-08-01")
EXPECTED = {
  "actor.pt": "9d1faec2f64e3924adbe587e931bce8b2f13385ee7c0b9cc7d2ce5f0b7d1ba63",
  "world_model.pt": "edc86c0fd19284dfeb59b6fa34f19a8865765ba924111a3fa4baed018e076cc1",
}


def now():
  return datetime.now(CST).isoformat(timespec="seconds")


def record(path, **data):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(dict(time=now(), **data), indent=2))
  tmp.replace(path)


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
  source = ROOT / "datasets/walk_pure_v0.1/packed"
  dest = OUT / "packed"
  dest.mkdir(exist_ok=True)
  ends = np.load(source / "motion_ends.npy")
  assert len(ends) == 103 and ends[-1] == 71834
  frames = [3536, 54548, 4215, 9580]
  # Six seconds each, sampled from four clips with both soles near the ground.
  for name in ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w",
               "joint_pos", "joint_vel"):
    data = np.load(source / f"{name}.npy")
    extra = data[frames].repeat(300, axis=0)
    if "vel" in name:
      extra.fill(0.)
    np.save(dest / f"{name}.npy", np.concatenate([data, extra]))
  np.save(dest / "motion_ends.npy", np.r_[ends, ends[-1] + 300 * np.arange(1, 5)])
  names = json.loads((source / "motion_names.json").read_text())
  (dest / "motion_names.json").write_text(json.dumps(names + [f"hold_{i}" for i in frames]))
  (dest / "joint_names.json").write_bytes((source / "joint_names.json").read_bytes())
  return dest


def check(path, steps):
  # Verify the last completed iteration, not just the latest periodic save.
  import torch
  hashes = {}
  for name in ("actor", "world_model", "critic"):
    p = path / f"{name}_{steps:07d}.pt"
    hashes[name] = sha(p)
    assert hashes[name] == sha(path / f"{name}.pt")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    tensors = list(torch.utils._pytree.tree_leaves(obj))
    if not tensors or not all(torch.isfinite(t).all() for t in tensors):
      raise ValueError(f"Invalid checkpoint {p}")
    if name == "actor":
      initial = torch.load(path / "actor_initial.pt", map_location="cpu", weights_only=True)
      if not any(not torch.equal(initial[k], v) for k, v in obj.items() if k.startswith("decoder.") and v.ndim == 2):
        raise ValueError("Actor did not update")
  return hashes


def launch(group, steps, seed, parent, dataset):
  name = ("smoke_" if steps == 200 else "") + group
  marker = OUT / f"{name}.done.json"
  if marker.exists():
    data = json.loads(marker.read_text())
    assert data["steps"] == steps and data["seed"] == seed
    assert data["sha256"] == check(Path(data["directory"]), steps)
    print(now(), "verified complete, skipping", name, flush=True)
    return
  log = OUT / f"{name}_{int(time.time())}.log"
  command = [
    sys.executable, "-u", "supermimic/src/supermimic/scripts/train.py",
    "SuperMimic-GenCoord-F1", "--num-envs", "1024", "--motion-file", str(dataset),
    "--runner.max-iterations", str(steps), "--runner.save-interval", "5000",
    "--runner.headless", "True", "--runner.actor-obs", "proprio",
    "--runner.history-length", "5", "--runner.run-name", "exp_sm_f1_4.5_" + name,
    "--runner.f45-group", group, "--runner.f45-parent", str(parent),
    "--runner.f45-seed", str(seed),
  ]
  env = dict(os.environ, PYTHONPATH=f"{ROOT}/supermimic/src:{ROOT}/mjlab_research/src",
             SM_MIX_MOTION="0.5", SM_MIX_VELOCITY="0.5", SM_VEL_RANGE="f1_walk",
             WANDB_MODE="offline", PYTHONUNBUFFERED="1", PYTHONHASHSEED=str(seed))
  print(now(), "START", name, log, flush=True)
  with log.open("x") as out:
    proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT)
    record(OUT / "status.json", state="running", group=name, seed=seed, steps=steps,
           log=str(log), pid=proc.pid, command=command)
    rc = proc.wait()
  if rc:
    raise RuntimeError(f"{name} exited {rc}, inspect {log}")
  with log.open() as f:
    directory = ROOT / next(line.split("Logging to ", 1)[1].strip()
                            for line in f if "[INFO] Logging to " in line)
  hashes = check(directory, steps)
  record(marker, group=name, seed=seed, steps=steps, directory=str(directory),
         log=str(log), sha256=hashes)
  print(now(), "DONE", name, directory, flush=True)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--parent", type=Path, default=PARENT)
  parser.add_argument("--seed", type=int, default=17)
  parser.add_argument("--smoke-only", action="store_true")
  args = parser.parse_args()
  os.chdir(ROOT)
  OUT.mkdir(exist_ok=True)
  with (OUT / "queue.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
      for name, digest in EXPECTED.items():
        if sha(args.parent / name) != digest:
          raise ValueError(f"Invalid parent {name}")
      dataset = prepare()
      steps = 200 if args.smoke_only else 80000
      for group in GROUPS:
        launch(group, steps, args.seed, args.parent, dataset)
      os.sync()
      state = "smoke_complete" if args.smoke_only else "complete"
      record(OUT / "status.json", state=state, groups=GROUPS, seed=args.seed)
      print(now(), state, flush=True)
    except Exception as exc:
      record(OUT / "status.json", state="failed", error=str(exc))
      raise


if __name__ == "__main__":
  main()
