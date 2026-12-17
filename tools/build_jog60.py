"""Build 50 Hz provisional 6.0-I references. No changes to human-reviewed files."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


from check_f1_motion_dataset import Sole, DEFAULT_MODEL, FIELDS, hinge_names
from f1_umr_to_mjlab_npz import angular_velocity

ROOT = Path(__file__).resolve().parents[1]
MAIN = [9, 11, 13, 17, 18, 21, 22]
EXTRA = [14, 15, 16]
HELD = [8, 19, 20, 25]
WALK = ROOT / "datasets/walk_pure_v0.1/packed"


def stand_pose():
    def field(name):
        return np.load(WALK / (name + ".npy"))

    q = field("root_quat_w")
    score = (
        np.linalg.norm(field("root_lin_vel_w"), axis=1)
        + 0.15 * np.linalg.norm(field("root_ang_vel_w"), axis=1)
        + 0.08 * np.linalg.norm(field("joint_vel"), axis=1)
        + 2 * np.linalg.norm(q[:, 1:3], axis=1)
    )
    ends = field("motion_ends")
    for end in np.r_[0, ends]:
        score[max(0, end - 15) : end + 15] = 1e4
    i = int(np.argmin(gaussian_filter1d(score, 4)))
    return np.r_[field("root_pos_w")[i], q[i], field("joint_pos")[i]], i


def align(frames):
    x = frames.astype(float).copy()
    orientation = Rotation.from_quat(x[:, [4, 5, 6, 3]])
    yaw = np.unwrap(orientation.as_euler("ZYX")[:, 0]).mean()
    r = Rotation.from_euler("z", -yaw)
    x[:, :3] = r.apply(x[:, :3])
    x[:, :2] -= x[:, :2].mean(0)
    x[:, 3:7] = (r * orientation).as_quat()[:, [3, 0, 1, 2]]
    x[x[:, 3] < 0, 3:7] *= -1
    return x


def feet(sole, frame):
    m, d = sole.model, sole.data
    d.qpos[:] = frame
    mj.mj_fwdPosition(m, d)
    heights = [
        np.min(v @ d.geom_xmat[g].reshape(3, 3)[2]) + d.geom_xpos[g, 2]
        for g, v in sole.parts
    ]
    return np.minimum.reduce(np.reshape(heights, (2, 2)), axis=1)


def smooth(u):
    t = np.clip(u, 0, 1)
    return t * t * t * (10 + t * (-15 + 6 * t))


def generate(sole, raw, stand, cadence, side):
    # Loop at same-side support with a short overlap. Preserve alternating feet.
    h = np.array([feet(sole, q) for q in raw])
    gap = gaussian_filter1d(h[:, 0] - h[:, 1], 2.2)
    edges = np.flatnonzero(np.diff(gap > 0)) + 1
    candidates = []
    for a, left in enumerate(edges[:-1]):
        if (gap[left] > 0) != bool(side):
            continue
        for b in range(a + 2, len(edges) - 1, 2):
            intervals = np.diff(edges[a : b + 2])
            if intervals.min() < 9 or intervals.max() > 30:
                continue
            i, j = (left + edges[a + 1]) // 2, (edges[b] + edges[b + 1]) // 2
            rate = 50 * (b - a) / (j - i)
            if i >= 6 and j + 6 < len(raw) and 2.12 <= rate <= 2.9:
                candidates.append((b - a, -abs(rate - cadence), i, j))
    if not candidates:
        raise ValueError(f"No clean support cycles: {edges}")
    _, _, i, j = max(candidates)
    period = j - i
    segment = raw[i:j].copy()
    segment[:, :2] -= np.linspace(-0.5, 0.5, period, endpoint=False)[:, None] * (
        raw[j, :2] - raw[i, :2]
    )
    segment[:, :2] -= segment[:, :2].mean(0)
    # Correct position and slope at the loop seam over a complete cycle.
    for k in range(-6, 6):
        a, b = raw[j + k].copy(), raw[i + k].copy()
        a[:2] -= raw[j, :2] - segment[0, :2]
        b[:2] -= raw[i, :2] - segment[0, :2]
        segment[k] = a + smooth((k + 6) / 12) * (b - a)
    segment[:, 3:7] /= np.linalg.norm(segment[:, 3:7], axis=1)[:, None]
    start, steady = 100, 160
    stop = steady + period * max(1, round(450 / period))
    end = stop + 70
    t = np.arange(end + 100)
    phase = np.select(
        [t < start, t < steady, t < stop, t < end], [0, 1, 2, 3], default=0
    )
    w = smooth((t - start) / 60) * smooth((end - t) / 70)
    cycle = segment[(t - steady) % period]
    q = stand + w[:, None] * (cycle - stand)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1)[:, None]
    # Track support points using damped least-squares leg IK through both ramps.
    m, d = sole.model, sole.data
    feet(sole, stand)
    ids = [m.body(x + "_ankle_roll_link").id for x in ("left", "right")]
    base = d.xpos[ids].copy()
    ref = np.array([feet(sole, f) for f in segment])
    # Estimate exchange frames from relative foot heights. UMR rolling
    # grounding leaves entire stance intervals above ground. Restrict flight
    # to short intervals around a verified crossing, preserving relative pose.
    sign = gaussian_filter1d(ref[:, 0] - ref[:, 1], 2.2, mode="wrap") < 0
    switches = np.flatnonzero(sign != np.roll(sign, 1))
    if len(switches) < 2 or np.diff(np.r_[switches, switches[0] + period]).min() < 9:
        raise ValueError(f"Non-alternating stride {switches}")
    delta = np.abs(np.arange(period)[:, None] - switches - 0.0 + 0.5)
    distance = np.minimum(delta, period - delta).min(1)
    # 64 ms illustrative flight arc. Smooth support/flight corners.
    arc = 4.905 * np.maximum(0.0, 0.032**2 - (distance * 0.02) ** 2)
    clearance = gaussian_filter1d(arc, 0.45, mode="wrap")
    anchors = []
    for frame in segment:
        feet(sole, frame)
        anchors.append(d.xpos[ids].copy())
    anchors = np.array(anchors)
    targets = anchors.copy()
    for leg in range(2):
        low = (sign == (leg == 0)) & (distance >= 2)
        # Smooth periodic contact-weighted anchor, fade outside stance.
        weight = gaussian_filter1d(low.astype(float), 2, mode="wrap")
        locked = gaussian_filter1d(
            anchors[:, leg, :2] * low[:, None], 2, axis=0, mode="wrap"
        )
        targets[:, leg, :2] += weight[:, None] * (
            locked / np.maximum(weight[:, None], 1e-9) - anchors[:, leg, :2]
        )
    J = np.zeros((6, m.nv))
    cols = [
        k + 6
        for k in range(29)
        if any(x in m.joint(k + 1).name for x in ("_hip_", "_knee_", "_ankle_"))
    ]
    for a in range(start, end):
        k = (a - steady) % period
        target = base + w[a] * (targets[k] - base)
        for _ in range(3):
            feet(sole, q[a])
            for leg, b in enumerate(ids):
                mj.mj_jacBody(m, d, J[3 * leg : 3 * leg + 3], None, b)
            jac = J[:, cols]
            dq = jac.T @ np.linalg.solve(
                jac @ jac.T + 0.003 * np.eye(6), (target - d.xpos[ids]).ravel()
            )
            q[a, np.array(cols) + 1] += np.clip(dq, -0.035, 0.035)
        # Preserve periodic clearance, adjust only the height residual from IK.
        z = feet(sole, q[a])
        q[a, 2] += w[a] * clearance[k] - z.min()
    h = np.array([feet(sole, f) for f in q])
    support = h <= 0.0025
    support[:100] = True
    for k in range(1, len(h)):
        support[k] |= (h[k] < 0.004) & support[k - 1]
    gate = np.where(t < start, 1.0, smooth((t - stop - 25) / 30))
    arrays = dict(
        root_pos_w=q[:, :3],
        root_quat_w=q[:, 3:7],
        joint_pos=q[:, 7:],
        root_lin_vel_w=np.gradient(q[:, :3], 0.02, axis=0),
        root_ang_vel_w=angular_velocity(q[:, 3:7], 0.02),
        joint_vel=np.gradient(q[:, 7:], 0.02, axis=0),
    )
    return (
        {k: v.astype("f") for k, v in arrays.items()},
        dict(phase=phase, support=support, gate=gate),
        h,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("E:/F1/resources/npz_data/筛选/OK/jog6_3db_umr"),
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets/jog_inplace_v0.1"
    )
    args = parser.parse_args()
    out = args.output
    for sub in ("npz", "packed", "validation"):
        (out / sub).mkdir(exist_ok=True, parents=True)
    rows = {
        int(r["idx"]): r
        for r in csv.DictReader((args.source / "index.csv").open(encoding="utf-8-sig"))
    }
    names = hinge_names(DEFAULT_MODEL)
    assert names == json.loads((WALK / "joint_names.json").read_text())
    sole = Sole(DEFAULT_MODEL)
    stand, frame = stand_pose()
    stand = align(stand[None])[0]
    stand[2] -= feet(sole, stand).min()
    print("stand", frame, feet(sole, stand))
    clips, labels, keys, report = [], [], [], []
    for idx in MAIN + EXTRA + HELD:
        r = rows[idx]
        path = args.source / r["npz"]
        with np.load(path) as a:
            assert a["fps"].item() == 50 and list(a["joint_names"]) == names
            raw = align(
                np.column_stack((a["root_pos_w"], a["root_quat_w"], a["joint_pos"]))
            )
        if idx in HELD:
            shutil.copyfile(path, out / "validation" / path.name)
            continue
        for side in range(2):
            try:
                data, y, h = generate(sole, raw, stand, float(r["cadence"]), side)
            except ValueError as err:
                print("skip", idx, side, err)
                continue
            key = f"jog_{idx:02d}_{side}"
            keys.append(key)
            y["source"] = np.full(len(h), idx)
            labels.append(y)
            clips.append(data)
            np.savez(
                out / "npz" / (key + ".npz"),
                **data,
                fps=np.array([50]),
                joint_names=names,
            )
            stat = dict(
                key=key,
                source=path.name,
                frames=len(h),
                max_dq=float(abs(data["joint_vel"]).max()),
                min_z=float(h.min()),
                air=float((~y["support"][y["phase"] == 2].any(1)).mean()),
            )
            report.append(stat)
            print(key, stat["frames"], round(stat["max_dq"], 2), round(stat["air"], 3))
    if len(keys) != 2 * len(MAIN + EXTRA):
        raise ValueError("Incomplete generation, check rejected cycles before packing")
    p = out / "packed"
    ends = np.cumsum([len(a["phase"]) for a in labels])
    for field in FIELDS:
        value = np.concatenate([d[field] for d in clips])
        assert np.isfinite(value).all()
        np.save(p / (field + ".npy"), value)
    np.save(p / "motion_ends.npy", ends)
    (p / "motion_names.json").write_text(json.dumps(keys))
    (p / "joint_names.json").write_text(json.dumps(names))
    np.savez(
        p / "jog_labels.npz",
        names=keys,
        ends=ends,
        **{k: np.concatenate([d[k] for d in labels]) for k in labels[0]},
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                stand_frame=frame,
                main=MAIN,
                extra=EXTRA,
                validation=HELD,
                clips=report,
                status="kinematic candidates, pending dynamic tracking",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
