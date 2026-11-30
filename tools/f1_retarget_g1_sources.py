"""Retarget the SMPL-X sources behind the G1 walk-only clips onto the Weichai F1-29.

The G1 dataset (``datasets/walk_only``, 63 clips) came from two places:

* 33 ACCAD clips retargeted by UMR to G1 (``E:/umr/umr_data/G1``);
* 30 CMU/HDM05 clips from the walk-gapfill batch (``datasets/walk_gapfill``).

Checked against ``E:/umr/umr_data/F1``: **28 of the 30 G1 UMR clips are already in
the F1 set** (``batch_g1_walking_24.py`` imported the F1 task table to keep them
aligned 1:1), plus the three ACCAD stand/sway/quick-walk clips. Only the 30
CMU/HDM05 sources are new for F1 -- those are the ones this script retargets.

Dedupe is by source file stem, so re-running after a partial batch is safe, and
a source that has since appeared under another F1 category is skipped.

    python tools/f1_retarget_g1_sources.py --dry-run
    python tools/f1_retarget_g1_sources.py --limit 1        # time one clip
    python tools/f1_retarget_g1_sources.py                  # the whole batch
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UMR_ROOT = Path(r"E:/umr")
UMR_PYTHON = Path(r"D:/conda/envs/umr/python.exe")
UMR_SCRIPT = UMR_ROOT / "scripts/retarget_smpl_to_humanoid_surface_vector.py"
UMR_CONFIG = UMR_ROOT / "configs/weichai_f1_29_base.json"
F1_DATA = UMR_ROOT / "umr_data/F1"
OUT_DIR = F1_DATA / "from_g1_walk"
BATCH_REPORT = REPO / "datasets/walk_gapfill/batch_report.json"
PILOT_SRC = Path(
  r"E:/G1/datasets/raw/source_20261124/hdm05_qpos/HDM_dg_03-01_01_120_stageii.npz"
)


def existing_f1_sources() -> set[str]:
  """Stems of every SMPL-X source already retargeted to F1."""
  import numpy as np

  stems: set[str] = set()
  for path in F1_DATA.rglob("*.npz"):
    if "__" in path.name:  # converted outputs live under npz/, skip them
      continue
    with np.load(path, allow_pickle=True) as data:
      if "source_data" in data.files:
        stems.add(Path(str(data["source_data"])).stem.lower())
  return stems


def collect_tasks() -> list[dict]:
  """(short name, source path, seq key) for the G1 walk-gapfill sources."""
  report = json.loads(BATCH_REPORT.read_text(encoding="utf-8"))
  tasks = []
  for row in report["results"]:
    if row.get("status") != "ok":
      continue
    src = Path(row["src"])
    tasks.append(
      {
        "short": row["stem"].replace("_stageii", ""),
        "source": src,
        "seq_key": src.stem,
        "subject": row.get("subject", ""),
        "archive": row.get("archive", ""),
        "source_seconds": row.get("seconds"),
      }
    )
  # The 30th walk-gapfill clip (HDM_dg_03-01_01_120) came from a separate pilot
  # run; its SMPL-X source is not in the tree, so it is listed but skipped.
  tasks.sort(key=lambda t: (t["archive"], t["short"]))
  return tasks


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--limit", type=int, default=0)
  parser.add_argument("--only", nargs="*", default=None, help="substring filter on the short name")
  parser.add_argument("--skip-existing", action="store_true", default=True)
  # Each solve is CPU bound (~20 frames/s on this box, one clip of 106 s took 13
  # min). 4 workers x 4 threads keeps all 20 logical cores busy without swapping.
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--threads", type=int, default=4, help="OMP threads per worker")
  args = parser.parse_args()

  for path in (UMR_PYTHON, UMR_SCRIPT, UMR_CONFIG, BATCH_REPORT):
    if not path.exists():
      raise SystemExit(f"missing {path}")

  covered = existing_f1_sources()
  tasks = collect_tasks()
  if args.only:
    tasks = [t for t in tasks if any(o.lower() in t["short"].lower() for o in args.only)]

  todo, skipped = [], []
  for task in tasks:
    if not task["source"].exists():
      skipped.append((task["short"], f"source missing: {task['source']}"))
      continue
    if args.skip_existing and task["seq_key"].lower() in covered:
      skipped.append((task["short"], "already retargeted to F1"))
      continue
    todo.append(task)
  if args.limit:
    todo = todo[: args.limit]

  print(f"F1 already covers {len(covered)} sources")
  print(f"tasks: {len(todo)} to retarget, {len(skipped)} skipped")
  for name, why in skipped:
    print(f"  skip {name:32s} {why}")
  if args.dry_run:
    for task in todo:
      print(f"  would retarget {task['short']:32s} {task['source_seconds']:6.1f}s"
            f"  {task['source'].name}")
    return 0

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  summary_path = OUT_DIR / "_batch_summary.json"
  prior: dict[str, dict] = {}
  if summary_path.exists():
    try:
      prior = {r["short"]: r for r in json.loads(summary_path.read_text(encoding="utf-8"))}
    except Exception:
      prior = {}

  results = []
  started = time.time()
  lock = threading.Lock()
  done = [0]
  child_env = {
    **os.environ,
    "OMP_NUM_THREADS": str(args.threads),
    "MKL_NUM_THREADS": str(args.threads),
    "OPENBLAS_NUM_THREADS": str(args.threads),
  }

  def work(task: dict) -> dict:
    out = OUT_DIR / f"{task['short']}_weichai_f1_29.npz"
    record = {
      "short": task["short"],
      "source": str(task["source"]),
      "source_seconds": task["source_seconds"],
      "archive": task["archive"],
      "out": str(out),
    }
    with lock:
      done[0] += 1
      tag = f"[{done[0]:02d}/{len(todo)}]"
    if out.exists():
      print(f"{tag} SKIP (exists) {task['short']}", flush=True)
      record["retarget"] = "ok"
      record["retarget_sec"] = prior.get(task["short"], {}).get("retarget_sec")
      return record
    print(f"{tag} retarget {task['short']} ({task['source_seconds']:.0f}s) ...", flush=True)
    start = time.time()
    code = subprocess.call(
      [
        str(UMR_PYTHON),
        str(UMR_SCRIPT),
        "--config", str(UMR_CONFIG),
        "--data", str(task["source"]),
        "--seq-key", task["seq_key"],
        "--out", str(out),
      ],
      cwd=str(UMR_ROOT),
      env=child_env,
    )
    elapsed = time.time() - start
    record["retarget"] = "ok" if code == 0 else f"fail({code})"
    record["retarget_sec"] = round(elapsed, 1)
    print(f"{tag}   -> {record['retarget']} in {elapsed:.0f}s ({task['short']})", flush=True)
    return record

  with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    futures = [pool.submit(work, task) for task in todo]
    for future in concurrent.futures.as_completed(futures):
      results.append(future.result())
      with lock:
        summary_path.write_text(
          json.dumps(results + list(prior.values()), ensure_ascii=False, indent=2),
          encoding="utf-8",
        )

  ok = sum(1 for r in results if r.get("retarget") == "ok")
  print("=" * 72)
  print(f"retargeted {ok}/{len(results)} in {(time.time() - started) / 60:.1f} min -> {OUT_DIR}")
  print(f"summary: {summary_path}")
  return 0 if ok == len(results) else 1


if __name__ == "__main__":
  sys.exit(main())