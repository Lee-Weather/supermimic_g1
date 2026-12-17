"""Short reset-to-reference PD probes. Not a test of a trained controller."""

import argparse
import csv
from pathlib import Path
import mujoco as mj
import numpy as np
from replay_f1_velocity_local import build_f1_model, DEFAULT_XML


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/jog_forward_v0.1",
    )
    args = parser.parse_args()
    root = args.root
    m, names, _, _ = build_f1_model(DEFAULT_XML, timestep=0.001)
    d = mj.MjData(m)
    records = []
    paths = sorted((root / "npz").glob("jog_*.npz"))
    for path in paths:
        with np.load(path) as a:
            assert list(a["joint_names"]) == names
            q = np.column_stack(
                [a[k] for k in ("root_pos_w", "root_quat_w", "joint_pos")]
            )
        # Compare free-base tracking over 160 ms. Each window starts on-reference.
        probes = [("start", i) for i in range(101, 172, 10)]
        probes += [("steady", i) for i in range(180, 220, 2)]
        probes += [("stop", len(q) - 180 + i) for i in range(0, 72, 10)]
        for phase, start in probes:
            mj.mj_resetData(m, d)
            d.qpos[:] = q[start]
            mj.mj_differentiatePos(m, d.qvel, 0.04, q[start - 1], q[start + 1])
            peak = 0.0
            errors = []
            for k in range(160):
                f = start + k // 20
                d.ctrl[:] = q[f + 1, 7:]
                mj.mj_step(m, d)
                peak = max(peak, float(np.abs(d.actuator_force).max()))
                errors.append(d.qpos[7:] - q[f + 1, 7:])
            records.append(
                dict(
                    clip=path.stem,
                    phase=phase,
                    start=start,
                    rms_rad=float(np.sqrt(np.mean(np.square(errors)))),
                    pos_error_m=float(np.linalg.norm(d.qpos[:3] - q[start + 8, :3])),
                    max_joint_Nm=peak,
                )
            )
    with (root / "tracking_probe.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    for key in ("rms_rad", "pos_error_m", "max_joint_Nm"):
        print(key, "median/max", np.percentile([r[key] for r in records], [50, 100]))
    print("worst", max(records, key=lambda r: r["max_joint_Nm"]))


if __name__ == "__main__":
    main()
