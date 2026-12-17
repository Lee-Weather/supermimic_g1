"""Short reset-to-reference PD probes. Not a test of a trained controller."""

import argparse
import csv
from pathlib import Path
import mujoco as mj
import numpy as np
from replay_f1_velocity_local import build_f1_model, DEFAULT_XML


from concurrent.futures import ProcessPoolExecutor


def init():
    global m, names, d
    m, names, _, _ = build_f1_model(DEFAULT_XML, timestep=0.001)
    d = mj.MjData(m)


def probe(job):
    path, phase, vx = job
    records = []
    with np.load(path) as a:
        assert list(a["joint_names"]) == names
        q = np.column_stack([a[k] for k in ("root_pos_w", "root_quat_w", "joint_pos")])

    probes = []
    for idx, name, count in [(1, "start", 2), (2, "run", 6), (3, "stop", 2)]:
        active = np.flatnonzero(phase == idx)
        for i in np.linspace(active[0] + 5, active[-1] - 10, count, dtype=int):
            probes.append((name, i))
    for i in np.where((phase == 2) & (np.abs(np.gradient(vx)) > 0.0001))[0][::30]:
        probes.append(("change", i))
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
                vx=float(vx[start]),
                start=start,
                rms_rad=float(np.sqrt(np.mean(np.square(errors)))),
                pos_error_m=float(np.linalg.norm(d.qpos[:3] - q[start + 8, :3])),
                max_joint_Nm=peak,
            )
        )

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/jog_forward_v0.3",
    )
    root = parser.parse_args().root
    with np.load(root / "packed/jog_labels.npz") as y:
        phase, vel = y["phase"], y["vx"]
        jobs = [
            (root / "npz" / (key + ".npz"), phase[i:j], vel[i:j])
            for key, i, j in zip(y["names"], np.r_[0, y["ends"][:-1]], y["ends"])
        ]
    with ProcessPoolExecutor(max_workers=6, initializer=init) as pool:
        records = [r for results in pool.map(probe, jobs) for r in results]
    print(root, len(records))
    with (root / "tracking_probe.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    for key in ("rms_rad", "pos_error_m", "max_joint_Nm"):
        print(key, "median/max", np.percentile([r[key] for r in records], [50, 100]))
    print("worst", max(records, key=lambda r: r["max_joint_Nm"]))


if __name__ == "__main__":
    main()
