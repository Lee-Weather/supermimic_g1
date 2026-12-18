"""启动 exp_sm_f1_6.5b（基于 6.3b 80k 无损热启的 30k 温和腰踝软边界微调，468D 接口）。"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARENT = "logs/SuperMimic-GenCoord-F1/2026-12-17_07-33-27"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="启动 30k 正式微调（默认 200 步冒烟）")
    parser.add_argument("--steps", type=int, default=30000, help="正式微调总步数（默认 30000）")
    parser.add_argument("--parent", type=str, default=DEFAULT_PARENT, help="6.3b (80k) 父模型目录")
    parser.add_argument("--parent-step", type=int, default=80000, help="父模型检查点步数")
    parser.add_argument("--seed", type=int, default=17, help="微调随机种子")
    parser.add_argument("--dry-run", action="store_true", help="仅打印命令行不执行")
    args = parser.parse_args()

    packed = ROOT / "datasets/jog_forward_v0.3/packed"
    parent_path = Path(args.parent)
    if not parent_path.is_absolute():
        parent_path = ROOT / parent_path
    steps = args.steps if args.full else 200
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
        f"Jog65b_ft63b_s{args.seed}_{steps}",
        "--runner.f65b-group",
        "J65B",
        "--runner.f65b-parent",
        str(parent_path),
        "--runner.f65b-parent-step",
        str(args.parent_step),
        "--runner.f65b-seed",
        str(args.seed),
    ]
    print(command, flush=True)
    if args.dry_run:
        return
    for path in (
        packed / "jog_labels.npz",
        packed / "motion_ends.npy",
        parent_path / f"actor_{args.parent_step:07d}.pt",
        parent_path / f"world_model_{args.parent_step:07d}.pt",
    ):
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
