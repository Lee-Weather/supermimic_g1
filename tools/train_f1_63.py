"""启动 exp_sm_f1_6.3（从 0 训练 10%–14% 真实腾空 + 低载护机 + 低漂移原地小跑，469D 接口，默认 200 步冒烟）。"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="启动 80k 正式训练（默认 200 步冒烟）")
    parser.add_argument("--seed", type=int, default=17, help="训练随机种子")
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令行不执行")
    args = parser.parse_args()

    packed = ROOT / "datasets/jog_inplace_v0.2/packed"
    steps = 80000 if args.full else 200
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
        f"Jog63_scratch_s{args.seed}_{steps}",
        "--runner.f63-group",
        "J63",
        "--runner.f63-seed",
        str(args.seed),
    ]
    print(command, flush=True)
    if args.dry_run:
        return
    for path in (packed / "jog_labels.npz", packed / "motion_ends.npy"):
        if not path.is_file():
            raise FileNotFoundError(path)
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
