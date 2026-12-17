"""Launch a single SL46 -> Jog60 run. Default is a 200-update smoke test."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PARENT = Path("/root/f1_46_20261214/logs/SuperMimic-GenCoord-F1/2026-12-14_03-21-41")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    parent = args.parent.resolve()
    packed = ROOT / "datasets/jog_inplace_v0.1/packed"
    steps = 60000 if args.full else 200
    command = [
        sys.executable,
        "-u",
        "supermimic/src/supermimic/scripts/train.py",
        "SuperMimic-GenCoord-F1",
        "--num-envs",
        "1024",
        "--motion-file",
        str(packed),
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
        f"Jog60_I_s{args.seed}_{steps}",
        "--runner.f60-parent",
        str(parent),
        "--runner.f60-seed",
        str(args.seed),
    ]
    print(command, flush=True)
    if args.dry_run:
        return
    for path in (
        packed / "jog_labels.npz",
        parent / "actor_0040000.pt",
        parent / "world_model_0040000.pt",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (
        not hashlib.sha256((parent / "actor_0040000.pt").read_bytes())
        .hexdigest()
        .startswith("732f871b218f")
    ):
        raise ValueError("Expected original SL46-40k actor")
    env = dict(
        os.environ,
        SM_MIX_MOTION="0.5",
        SM_MIX_VELOCITY="0.5",
        SM_VEL_RANGE="f1_walk",
        WANDB_MODE="offline",
        PYTHONHASHSEED=str(args.seed),
        PYTHONPATH=os.pathsep.join(
            [str(ROOT / "supermimic/src"), str(ROOT / "mjlab_research/src")]
        ),
    )
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
