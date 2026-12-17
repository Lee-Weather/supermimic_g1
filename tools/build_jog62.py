"""Route A: phase-registered HumanEva circle runs -> straight F1 references."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation as R

from build_jog61 import (
    ROOT,
    Sole,
    DEFAULT_MODEL,
    hinge_names,
    feet,
    smooth,
    build_perm_sign,
    mirror_segment,
    FIELDS,
    support_labels,
    angular_velocity,
    verify_mirror_fk_sample,
)


def template(q, perm, sign):
    # Register complete strides by peak left knee flexion. Remove slow yaw
    # but retain pelvis counter-rotation and lateral motion in the heading frame.
    e = R.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")
    e[:, 0] = np.unwrap(e[:, 0])
    peaks = find_peaks(q[:, 27], distance=30, prominence=0.35)[0]
    pairs = [(a, b) for a, b in zip(peaks, peaks[1:]) if 35 <= b - a <= 44]
    period = int(2 * round(np.median([b - a for a, b in pairs]) / 2))
    strides = []
    for a, b in pairs:
        u = np.arange(b - a + 1) / (b - a)
        y = e[a : b + 1].copy()
        y[:, 0] -= np.linspace(y[0, 0], y[-1, 0], len(y))
        xy = np.diff(q[a : b + 1, :2], axis=0)
        yaw = e[a:b, 0]
        lateral = np.r_[0, np.cumsum(xy[:, 1] * np.cos(yaw) - xy[:, 0] * np.sin(yaw))]
        v = np.c_[lateral, y, q[a : b + 1, 7:]]
        v -= u[:, None] * (v[-1] - v[0])
        strides.append(
            np.array([np.interp(np.arange(period) / period, u, c) for c in v.T]).T
        )
    v = np.median(strides, axis=0)
    v[:, :2] -= v[:, :2].mean(0)
    opposite = np.roll(v, period // 2, axis=0)
    opposite[:, [0, 1, 3]] *= -1
    opposite[:, 4:] = opposite[:, 4 + perm] * sign
    v = 0.5 * (v + opposite)
    v[:, 0] = np.clip(v[:, 0], -0.028, 0.028)
    v[:, 2] = np.clip(v[:, 2], -0.045, 0.085)
    return v, len(pairs)


def generate(s, raw, stand, perm, sign):
    m, d = s.model, s.data
    v, ncycles = template(raw, perm, sign)
    P = len(v)
    start, steady = 100, 180
    stop = steady + P * round(500 / P)
    end = stop + 80
    t = np.arange(end + 100)
    phase = np.select(
        [t < start, t < steady, t < stop, t < end], [0, 1, 2, 3], default=0
    )
    w = smooth((t - start) / 80) * smooth((end - t) / 80)
    vx = 0.8 * w
    x = np.r_[0, np.cumsum(0.01 * (vx[1:] + vx[:-1]))]
    k = (t - steady) % P
    cyc = v[k]
    q = np.tile(stand, (len(t), 1))
    q[:, 0] = x
    q[:, 1] = w * cyc[:, 0]
    q[:, 2] += w * (0.557 - 0.006 * np.cos(4 * np.pi * k / P) - stand[2])
    q[:, 3:7] = R.from_euler("ZYX", cyc[:, 1:4] * w[:, None]).as_quat()[:, [3, 0, 1, 2]]
    q[:, 7:] += w[:, None] * (cyc[:, 4:] - stand[7:])
    limits = m.jnt_range[1:]
    q[:, 7:] = np.clip(q[:, 7:], *limits.T)
    ids = [m.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    feet(s, stand)
    base = d.xpos[ids].copy()
    rot0 = R.from_matrix(d.xmat[ids].reshape(2, 3, 3)).as_rotvec()
    targets = np.zeros((len(t), 2, 3))
    rots = np.zeros_like(targets)
    for leg in range(2):
        # Foot planted at a fixed world point until toe-off. Blend the
        # previous and next placements only in swing, including on ramps.
        offset = steady + (1 - leg) * P // 2
        r = (t - offset) % P
        prev = np.clip(t - r, 0, len(t) - 1)
        nxt = np.clip(t - r + P, 0, len(t) - 1)
        width = P / 4 - 1.6
        u = np.clip((r - width) / (P - 2 * width), 0, 1)
        # Avoid jumping into a partial swing at the two static boundaries.
        mix = smooth(u) * smooth((t - start) / 10)
        mix = 1 - (1 - mix) * smooth((end - t) / 10)

        def placement(j):
            a = np.tile(base[leg], (len(j), 1))
            a[:, 0] += x[j] + w[j] * (-0.006 - base[leg, 0])
            a[:, 1] += w[j] * ((1 - 2 * leg) * 0.078 - base[leg, 1])
            return a

        targets[:, leg] = (
            placement(prev) * (1 - mix[:, None]) + placement(nxt) * mix[:, None]
        )
        lift = np.sin(np.pi * u) ** 2
        targets[:, leg, 2] += w * (
            0.078 * lift + 0.010 * np.sin(np.pi * u) ** 2 * np.sin(2 * np.pi * u)
        )
        ramp = np.maximum(w, (w[prev] + w[nxt]) / 2)
        targets[:, leg, 2] += (
            0.033
            * lift
            * np.sin(np.pi * ramp)
            * smooth((t - start) / 10)
            * smooth((end - t) / 10)
        )
        rots[:, leg] = rot0[leg] * (1 - w[:, None])
        rots[:, leg, 1] += w * 0.29 * lift * (1 + 0.55 * np.sin(2 * np.pi * u))
    targetR = R.from_rotvec(rots.reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    J = np.zeros((2, 6, m.nv))
    cols = np.arange(m.nv - 12, m.nv).reshape(2, 6)
    for i in range(start + 1, end):
        q[i, [27, 33]] = np.maximum(q[i, [27, 33]], 0.25 * w[i])
        for it in range(9):
            feet(s, q[i])
            err = R.from_matrix(
                targetR[i] @ d.xmat[ids].reshape(2, 3, 3).transpose(0, 2, 1)
            ).as_rotvec()
            err = np.c_[targets[i] - d.xpos[ids], 0.15 * err]
            if abs(err).max() < 1e-5:
                break
            for leg, b in enumerate(ids):
                mj.mj_jacBody(m, d, J[leg, :3], J[leg, 3:], b)
            J[:, 3:] *= 0.15
            A = np.take_along_axis(J, cols[:, None, :], axis=2)
            AT = A.transpose(0, 2, 1)
            dq = AT @ np.linalg.solve(A @ AT + 0.00005 * np.eye(6), err[:, :, None])
            q[i, -12:] = np.clip(
                q[i, -12:] + np.clip(dq.ravel(), -0.2, 0.2), *limits[-12:].T
            )
        q[i, 2] -= feet(s, q[i]).min() - w[i] * max(
            0, 0.012 - 5.9 * (0.02 * (abs(k[i] % (P / 2) - P / 4))) ** 2
        )
    h = np.array([feet(s, f) for f in q])
    support = support_labels(np.round(h, 5))
    data = dict(
        root_pos_w=q[:, :3],
        root_quat_w=q[:, 3:7],
        joint_pos=q[:, 7:],
        root_lin_vel_w=np.gradient(q[:, :3], 0.02, axis=0),
        root_ang_vel_w=angular_velocity(q[:, 3:7], 0.02),
        joint_vel=np.gradient(q[:, 7:], 0.02, axis=0),
    )
    y = dict(
        phase=phase,
        support=support,
        gate=np.where(t < start, 1.0, smooth((t - stop - 50) / 30)),
        vx=vx,
    )
    return {a: b.astype("f") for a, b in data.items()}, y, P, ncycles


def measure(s, data, y):
    q = np.column_stack([data[k] for k in ("root_pos_w", "root_quat_w", "joint_pos")])
    m, d = s.model, s.data
    h = []
    slip = []
    for i, f in enumerate(q):
        h.append(feet(s, f))
        if not i:
            prev = {
                g: (d.geom_xmat[g].reshape(3, 3).copy(), d.geom_xpos[g].copy())
                for g, _ in s.parts
            }
            continue
        for leg in np.where(y["support"][i] & y["support"][i - 1])[0]:
            # Speed of material point currently lowest on the collision mesh.
            candidates = []
            for g, verts in s.parts[2 * leg : 2 * leg + 2]:
                mat = d.geom_xmat[g].reshape(3, 3)
                vertex = verts[np.argmin(verts @ mat[2])]
                point = mat @ vertex + d.geom_xpos[g]
                candidates.append((point[2], point, g, vertex))
            _, pt, g, v = min(candidates, key=lambda a: a[0])
            speed = 50 * np.linalg.norm((pt - prev[g][0] @ v - prev[g][1])[:2])
            slip.append((speed, y["phase"][i], i))
        prev = {
            g: (d.geom_xmat[g].reshape(3, 3).copy(), d.geom_xpos[g].copy())
            for g, _ in s.parts
        }
    h = np.array(h)
    steady = y["phase"] == 2
    slip = np.array(slip)
    air = ~y["support"][steady].any(1)
    assert np.allclose(h.min(1).clip(max=0), 0, atol=1e-5)
    assert np.all(h[y["support"]] < 0.0101) and np.all(h[~y["support"]] > 0.0049)
    assert np.all(
        (q[:, 7:] >= m.jnt_range[1:, 0] - 1e-6)
        & (q[:, 7:] <= m.jnt_range[1:, 1] + 1e-6)
    )
    assert y["support"][y["phase"] == 0].all()
    return dict(
        frames=len(q),
        steady_frames=int(steady.sum()),
        vx=float(data["root_lin_vel_w"][steady, 0].mean()),
        dy_m=float(np.ptp(q[steady, 1])),
        air=float(air.mean()),
        peak_clearance_mm=float(h[steady].min(1).max() * 1000),
        slip_p95=float(np.percentile(slip[slip[:, 1] == 2, 0], 95)),
        all_slip_p95=float(np.percentile(slip[:, 0], 95)),
        max_joint_speed=float(abs(data["joint_vel"]).max()),
        max_vz=float(abs(data["root_lin_vel_w"][:, 2]).max()),
        peak_joint=int(abs(data["joint_vel"]).max(0).argmax()),
        worst_frame=int(slip[slip[:, 0].argmax(), 2]),
        max_slip=float(slip[:, 0].max()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("E:/F1/resources/npz_data/筛选/OK/jog6_3db_umr"),
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets/jog_forward_v0.1"
    )
    args = parser.parse_args()
    rows = list(
        csv.DictReader(
            (args.source / "index.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    )
    names = hinge_names(DEFAULT_MODEL)
    s = Sole(DEFAULT_MODEL)
    defaults = json.loads(
        Path(__file__).with_name("configs").joinpath("jog62_stand.json").read_text()
    )
    stand = np.r_[0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0, [defaults[n] for n in names]]
    stand[2] -= feet(s, stand).min()
    perm, sign = build_perm_sign(names)
    for split, indices in [("train", range(4)), ("validation", range(4, 6))]:
        out = args.output if split == "train" else args.output / split
        p = out / "packed"
        for folder in (p, out / "npz"):
            folder.mkdir(parents=True, exist_ok=True)
        records = []
        clips = []
        labels = []
        keys = []
        for idx in indices:
            row = next(r for r in rows if int(r["idx"]) == idx)
            assert row["group"] == "A_JOG_0.8"
            with np.load(args.source / row["npz"]) as a:
                assert list(a["joint_names"]) == names and a["fps"].item() == 50
                q = np.c_[a["root_pos_w"], a["root_quat_w"], a["joint_pos"]].astype(
                    float
                )
            data, y, P, n = generate(s, q, stand, perm, sign)
            mir = mirror_segment(data, perm, sign)
            assert verify_mirror_fk_sample(data, mir) < 1e-4
            for suffix, d in [("", data), ("m", mir)]:
                key = f"jog_{idx:02d}_0{suffix}"
                yy = dict(y, source=np.full(len(y["phase"]), idx))
                if suffix:
                    yy["support"] = y["support"][:, ::-1].copy()
                stats = measure(s, d, yy)
                print(key, {k: round(v, 4) for k, v in stats.items()}, flush=True)
                records.append(
                    dict(key=key, source=row["npz"], cycles_used=n, period=P, **stats)
                )
                keys.append(key)
                clips.append(d)
                labels.append(yy)
                np.savez(
                    out / "npz" / (key + ".npz"),
                    **d,
                    fps=np.array([50]),
                    joint_names=names,
                )
        ends = np.cumsum([len(y["phase"]) for y in labels])
        for k in FIELDS:
            val = np.concatenate([d[k] for d in clips])
            assert np.isfinite(val).all()
            np.save(p / (k + ".npy"), val)
        np.save(p / "motion_ends.npy", ends)
        for k, a in [("motion", keys), ("joint", names)]:
            (p / (k + "_names.json")).write_text(json.dumps(a))
        np.savez(
            p / "jog_labels.npz",
            names=keys,
            ends=ends,
            **{k: np.concatenate([y[k] for y in labels]) for k in labels[0]},
        )
        (out / "manifest.json").write_text(
            json.dumps(
                dict(split=split, fps=50, frames=int(ends[-1]), clips=records), indent=2
            )
        )


if __name__ == "__main__":
    main()
