"""Multi-cycle HumanEva and BML -> straight F1 references."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ProcessPoolExecutor
from build_jog62 import measure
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


HELD = {4, 5, 8, 19, 20, 25}
EXTRA = {(26, 125), (27, 218), (28, 125), (30, 95), (31, 106)}


def plans(rows):
    with (Path(__file__).parent / "configs/jog62_strides.csv").open(
        encoding="utf-8-sig"
    ) as f:
        audit = list(csv.DictReader(f))
    for idx in [29, 27, 31, 26, 28, 30, *range(26)]:
        groups = []
        for r in audit:
            if int(r["idx"]) != idx:
                continue
            assert r["file"] == rows[idx]["name"]
            a, b = int(r["start"]), int(r["end_exclusive"])
            if idx >= 26:
                if int(r["candidate"]) == 0 and (idx, a) not in EXTRA:
                    continue
            elif not (2.3 <= float(r["steps_s"]) <= 2.8 and float(r["air10"]) >= 0.05):
                continue
            if not groups or groups[-1][-1] != a:
                groups.append([a])
            groups[-1].append(b)
        blocks = []
        for g in groups:
            count = len(g) - 1
            if idx < 6 and count < 2:
                continue
            cuts = (
                np.linspace(0, count, int(np.ceil(count / 10)) + 1).round().astype(int)
            )
            blocks.extend(g[i : j + 1] for i, j in zip(cuts, cuts[1:]))
        for part, bounds in enumerate(blocks):
            yield idx, part, bounds, rows[idx]


def template(q, bounds, perm, sign, group):
    P = int(np.clip(2 * round(np.mean(np.diff(bounds)) / 2), 38, 42))
    e = R.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")
    e[:, 0] = np.unwrap(e[:, 0])
    bank = []
    for a, b in zip(bounds, bounds[1:]):
        u = np.arange(b - a + 1) / (b - a)
        y = e[a : b + 1].copy()
        y[:, 0] -= np.linspace(y[0, 0], y[-1, 0], len(y))
        xy = np.diff(q[a : b + 1, :2], axis=0)
        yaw = e[a:b, 0]
        lat = np.r_[0, np.cumsum(xy[:, 1] * np.cos(yaw) - xy[:, 0] * np.sin(yaw))]
        v = np.c_[lat, y, q[a : b + 1, 7:]]
        # Split seam error equally across endpoints instead of losing stride offsets.
        v -= (u[:, None] - 0.5) * (v[-1] - v[0])
        v[:, :2] -= v[:, :2].mean(0)
        bank.append(np.array([np.interp(np.arange(P) / P, u, c) for c in v.T]).T)
    block = np.array(bank)
    shift = np.argmax(block[:, :, 24].mean(0))
    block = np.roll(block, -shift, axis=1)
    opposite = np.roll(block, P // 2, axis=1)
    opposite[:, :, [0, 1, 3]] *= -1
    opposite[:, :, 4:] = opposite[:, :, 4 + perm] * sign
    mix = 0.43 if group == "A" else 0.18
    v = ((1 - mix) * block + mix * opposite).reshape(-1, 33)
    v = gaussian_filter1d(v, 1.45, axis=0, mode="wrap")
    v[:, 3] -= v[:, 3].mean()
    v[:, :4] = np.clip(
        v[:, :4], [-0.023, -0.16, -0.045, -0.075], [0.023, 0.16, 0.085, 0.075]
    )
    return v, P


def generate(s, raw, stand, perm, sign, bounds, group, variant):
    m, d = s.model, s.data
    v, P = template(raw, bounds, perm, sign, group)
    ncycles = len(bounds) - 1
    start, steady = 100, 180
    stop = steady + P * max(ncycles, 10) + (variant % 4) * P // 4
    end = stop + 80
    t = np.arange(end + 100)
    phase = np.select(
        [t < start, t < steady, t < stop, t < end], [0, 1, 2, 3], default=0
    )
    w = smooth((t - start) / 80) * smooth((end - t) / 80)
    vx = 0.8 * w
    x = np.r_[0, np.cumsum(0.01 * (vx[1:] + vx[:-1]))]
    k = (t - steady) % P
    cyc = v[(t - steady) % len(v)]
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
            np.clip(0.082 + 0.015 * (cyc[:, 24 + 6 * leg] - 1.0), 0.078, 0.088) * lift
            + 0.010 * np.sin(np.pi * u) ** 2 * np.sin(2 * np.pi * u)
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
        rots[:, leg, 1] += (
            w
            * np.clip(0.235 + 0.065 * (cyc[:, 25 + 6 * leg] + 0.20), 0.20, 0.26)
            * lift
            * (1 + 0.55 * np.sin(2 * np.pi * u))
        )
    targetR = R.from_rotvec(rots.reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    J = np.zeros((2, 6, m.nv))
    cols = np.arange(m.nv - 12, m.nv).reshape(2, 6)
    for i in range(start + 1, end):
        q[i, [27, 33]] = np.maximum(q[i, [27, 33]], 0.25 * w[i])
        for it in range(10):
            d.qpos[:] = q[i]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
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


def init():
    global s, stand, perm, sign, names
    s = Sole(DEFAULT_MODEL)
    names = hinge_names(DEFAULT_MODEL)
    perm, sign = build_perm_sign(names)
    defaults = json.loads(
        (Path(__file__).parent / "configs/jog62_stand.json").read_text()
    )
    stand = np.r_[0.0, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0, [defaults[n] for n in names]]
    stand[2] -= feet(s, stand).min()


def build(job):
    source, idx, part, bounds, row = job
    group = row["group"][0]
    with np.load(source / row["npz"]) as a:
        assert list(a["joint_names"]) == names and a["fps"].item() == 50
        q = np.c_[a["root_pos_w"], a["root_quat_w"], a["joint_pos"]].astype(float)
    data, y, P, n = generate(s, q, stand, perm, sign, bounds, group, idx + part)
    mir = mirror_segment(data, perm, sign)
    result = []
    for suffix, d in [("", data), ("m", mir)]:
        key = f"jog_{idx:02d}_{part}{suffix}"
        yy = dict(y, source=np.full(len(y["phase"]), idx))
        if suffix:
            yy["support"] = y["support"][:, ::-1].copy()
        stats = measure(s, d, yy)
        rec = dict(
            key=key,
            source=row["npz"],
            group=group,
            source_edges=bounds,
            cycles_used=n,
            period=P,
            expanded=(idx, bounds[0]) in EXTRA,
            **stats,
        )
        result.append((rec, d, yy))
    print(
        key,
        round(stats["max_joint_speed"], 2),
        round(stats["slip_p95"], 4),
        round(stats["max_slip"], 3),
        round(stats["air"], 3),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("E:/F1/resources/npz_data/筛选/OK/jog6_3db_umr"),
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets/jog_forward_v0.2"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    names = hinge_names(DEFAULT_MODEL)
    rows = {
        int(r["idx"]): r
        for r in csv.DictReader(
            (args.source / "index.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    }
    jobs = [(args.source, *plan) for plan in plans(rows)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        built = list(pool.map(build, jobs))
    for split in ("train", "validation"):
        out = args.output if split == "train" else args.output / split
        p = out / "packed"
        for folder in (p, out / "npz"):
            folder.mkdir(parents=True, exist_ok=True)
        records = []
        clips = []
        labels = []
        keys = []
        for job, pair in zip(jobs, built):
            if (job[1] in HELD) != (split == "validation"):
                continue
            for r, d, yy in pair:
                key = r["key"]
                assert (
                    r["max_joint_speed"] < 14.5
                    and r["slip_p95"] < 0.05
                    and 0.05 < r["air"] < 0.22
                ), r
                records.append(r)
                clips.append(d)
                labels.append(yy)
                keys.append(key)
                np.savez(
                    out / "npz" / (key + ".npz"),
                    **d,
                    fps=np.array([50]),
                    joint_names=names,
                )
        assert (
            verify_mirror_fk_sample(
                *[
                    {k: np.concatenate([d[k] for d in clips[side::2]]) for k in FIELDS}
                    for side in (0, 1)
                ]
            )
            < 1e-4
        )
        with (out / "clips.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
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
