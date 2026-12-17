"""Verify packed v0.3 arrays, subject split, commands, and reference contact stats."""

from pathlib import Path
import argparse
import csv
import json
import re
import numpy as np
from build_jog62_v03 import PROFILES, DEFAULT_MODEL, Sole, feet


def audit(folder):
    p = folder / "packed"
    records = json.loads((folder / "manifest.json").read_text())["clips"]
    with np.load(p / "jog_labels.npz") as z:
        y = dict(z)
    assert (
        list(y["names"])
        == json.loads((p / "motion_names.json").read_text())
        == [r["key"] for r in records]
    )
    assert set(y["names"]) == {f.stem for f in (folder / "npz").glob("*.npz")}
    assert np.array_equal(y["ends"], np.load(p / "motion_ends.npy"))
    packed = {
        f.stem: np.load(f, mmap_mode="r")
        for f in p.glob("*.npy")
        if f.stem != "motion_ends"
    }
    names = json.loads((p / "joint_names.json").read_text())
    joints = packed["joint_pos"]
    ix = [names.index(side + "_ankle_pitch_joint") for side in ("left", "right")]
    ankle = joints[:, ix].astype(float)
    assert ankle.min() >= -0.42 and ankle.max() <= 0.48
    assert np.all(joints[y["phase"] == 0] == joints[0])
    knees = joints[y["phase"] == 2][
        :, [names.index(side + "_knee_pitch_joint") for side in ("left", "right")]
    ]
    air = y["ballistic"]
    assert np.array_equal(air, ~y["support"].any(1))
    assert (y["phase"][air] != 0).all()
    edges = np.flatnonzero(np.diff(np.r_[False, air, False])).reshape(-1, 2)
    before = y["support"][edges[:, 0] - 1]
    after = y["support"][edges[:, 1]]
    assert (before.sum(1) == 1).all() and np.array_equal(after, before[:, ::-1])
    durations = edges[:, 1] - edges[:, 0]
    assert np.isin(durations, [3, 4]).all()
    sole = Sole(DEFAULT_MODEL)
    com = np.full(len(air), np.nan)
    clear = np.full(len(air), np.nan)
    # Independent FK on the saved single-precision frames, including both contacts.
    q = np.c_[packed["root_pos_w"], packed["root_quat_w"], joints]
    for i in np.flatnonzero(air | np.roll(air, 1) | np.roll(air, -1)):
        clear[i] = feet(sole, q[i]).min()
        com[i] = sole.data.subtree_com[0, 2]
    az = np.diff(com, n=2)[air[1:-1]] * 2500
    peaks = sum(not (com[a] > com[a - 1] and com[b - 1] > com[b]) for a, b in edges)
    summary = dict(
        ankle_min=ankle.min(0).tolist(),
        ankle_max=ankle.max(0).tolist(),
        near_guard=(ankle < -0.41998).sum(0).tolist(),
        below_deploy=(ankle < -0.45).sum(0).tolist(),
        mechanical_min=(ankle <= -0.52359).sum(0).tolist(),
        knee_p50_p95_max_deg=np.percentile(np.rad2deg(knees), [50, 95, 100]).tolist(),
        root_z_median_m=float(np.median(q[y["phase"] == 2, 2])),
        counts_3_4=[int((durations == n).sum()) for n in (3, 4)],
        clearance_min_median_max_mm=np.percentile(
            clear[air] * 1000, [0, 50, 100]
        ).tolist(),
        com_az_min_median_max=np.percentile(az, [0, 50, 100]).tolist(),
        noninterior_peaks=int(peaks),
        stand_max_diff_rad=float(np.max(abs(joints[y["phase"] == 0] - joints[0]))),
    )
    print(summary, flush=True)
    (folder / "kinematics.json").write_text(json.dumps(summary, indent=2))
    assert (
        abs(az + 9.81).max() < 0.002
        and not peaks
        and clear[air].min() >= 0.014
        and clear[air].max() <= 0.018
    )
    people = set()
    stats = []
    for i, j, r in zip(np.r_[0, y["ends"][:-1]], y["ends"], records):
        people.add(re.search(r"(Subject_\d+|S\d+)_", r["source"])[1])
        with np.load(folder / "npz" / (r["key"] + ".npz")) as a:
            for k, v in packed.items():
                assert np.array_equal(a[k], v[i:j])
            assert list(a["joint_names"]) == json.loads(
                (p / "joint_names.json").read_text()
            )
            assert a["fps"].item() == 50
            assert np.allclose(a["joint_pos"][0], a["joint_pos"][-1])
            assert np.allclose(np.linalg.norm(a["root_quat_w"], axis=1), 1)
        vx = y["vx"][i:j]
        phase = y["phase"][i:j]
        assert np.array_equal(phase[np.r_[True, np.diff(phase) != 0]], [0, 1, 2, 3, 0])
        assert (
            np.max(
                abs(np.gradient(packed["root_pos_w"][i:j, 0].astype(float), 0.02) - vx)
            )
            < 0.001
        )
        assert np.allclose(y["run_mode"][i:j], np.isin(phase, [1, 2]))
        assert (y["profile"][i:j] == list(PROFILES).index(r["profile"])).all()
        assert np.max(abs(np.diff(vx))) < 0.03
        progression = np.diff(y["stride_phase"][i:j]) % 1
        assert np.all((progression > 0.021) & (progression < 0.028))
        run = vx[phase == 2]
        assert np.allclose([min(run), max(run)], [min(r["levels"]), max(r["levels"])])
        assert all(np.sum(np.isclose(run, v)) >= 50 for v in r["levels"])
    for profile in PROFILES:
        subset = [r for r in records if r["profile"] == profile]
        mask = (y["profile"] == list(PROFILES).index(profile)) & (y["phase"] == 2)
        stats.append(
            dict(
                profile=profile,
                clips=len(subset),
                air_percent=round(100 * (~y["support"][mask].any(1)).mean(), 3),
                clearance_mm=round(float(np.median(clear[mask & air]) * 1000), 3),
                ankle_below_deploy=int((ankle[mask] < -0.45).sum()),
                max_dq=round(max(r["max_joint_speed"] for r in subset), 3),
                slip_p95_max=round(max(r["slip_p95"] for r in subset), 5),
                max_slip=round(max(r["max_slip"] for r in subset), 4),
            )
        )
    print(folder, len(people), len(records), len(y["vx"]), len(y["vx"]) / 50)
    for r in stats:
        print(*r.values())
    with (folder / "speed_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stats[0])
        w.writeheader()
        w.writerows(stats)
    return people


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/jog_forward_v0.3",
    )
    root = parser.parse_args().root
    assert not audit(root) & audit(root / "validation")
