"""Multi-cycle HumanEva and BML -> straight F1 references."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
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


from build_jog62_v02 import HELD, EXTRA, plans, template

PROFILES = {
    "v60": [0.6],
    "v70": [0.7],
    "v80": [0.8],
    "v90": [0.9],
    "up": [0.6, 0.7, 0.8, 0.9],
    "down": [0.9, 0.8, 0.7, 0.6],
    "mix": [0.8, 0.6, 0.9, 0.7, 0.8],
    "fine": [0.8, 0.75, 0.85, 0.8],
}


def ballistic(s, q, cycle, nominal, steady, stop, limits):
    """Constrain whole-body COM_z between the two actual contact samples.
    Shorten the legs in the air, keeping the pitch chain approximately level.
    """
    air = np.zeros(len(q), bool)
    z = np.zeros(len(q))
    for i in range(steady, stop):
        feet(s, q[i])
        z[i] = s.data.subtree_com[0, 2]
    centers = np.interp(
        np.arange(np.floor(cycle[steady] * 2) / 2 + 0.25, cycle[stop], 0.5),
        cycle,
        np.arange(len(q)),
    )
    for center in centers:
        count = 3 if nominal[int(center)] < 0.75 else 4
        left = int(np.floor(center - (count + 1) / 2 + 0.5))
        right = left + count + 1
        if left < steady or right >= stop:
            continue
        for i in range(left + 1, right):
            air[i] = True
            u = (i - left) / (right - left)
            com = (
                (1 - u) * z[left]
                + u * z[right]
                + 0.5 * 9.81 * 0.02**2 * (i - left) * (right - i)
            )
            goal = 0.0145 + 0.003 * (1 - (2 * u - 1) ** 2)
            f = q[i]
            # Interpolate through the exchange before tucking. Do not carry
            # a stance IK singularity through the unsupported phase.
            f[-12:] = (1 - u) * q[left, -12:] + u * q[right, -12:]
            for it in range(12):
                h = feet(s, f)
                offset = com - s.data.subtree_com[0, 2]
                f[2] += offset
                gap = h + offset
                err = goal - gap
                if abs(err.max()) < 0.00008 or it == 11:
                    break
                # Vertical displacement per radian of knee flexion for two links.
                knees = f[[27, 33]]
                delta = np.clip(
                    err / np.maximum(0.137 * np.sin(knees), 0.036), -0.08, 0.12
                )
                if err.max() > 0:
                    delta = np.maximum(delta, 0)
                else:
                    delta = np.maximum(delta, err.max() / 0.09)
                delta = np.maximum(delta, 0.18 - knees)
                for leg in range(2):
                    cols = np.array([24, 27, 28]) + 6 * leg
                    f[cols] = np.clip(
                        f[cols] + delta[leg] * np.array([-0.58, 1.0, -0.42]),
                        *limits[cols - 7].T,
                    )
    return air


def generate(s, raw, stand, perm, sign, bounds, group, variant, profile):
    m, d = s.model, s.data
    v, P = template(raw, bounds, perm, sign, group)
    ncycles = len(bounds) - 1
    levels = PROFILES[profile]
    start = 100
    steady = start + [60, 80, 100][variant % 3]
    stop = (
        steady + (440 if len(levels) == 1 else 130 * len(levels)) + 10 * (variant % 4)
    )
    end = stop + [100, 60, 80][variant % 3]
    t = np.arange(end + 100)
    phase = np.select(
        [t < start, t < steady, t < stop, t < end], [0, 1, 2, 3], default=0
    )
    w = smooth((t - start) / (steady - start)) * smooth((end - t) / (end - stop))
    nominal = np.full(len(t), levels[0])
    for j, (a, b) in enumerate(zip(levels, levels[1:]), 1):
        nominal += (b - a) * smooth((t - steady - 130 * j + 30) / 60)
    vx = nominal * w
    x = np.r_[0, np.cumsum(0.01 * (vx[1:] + vx[:-1]))]
    # Integrate phase continuously and retime the original multi-stride block.
    period = 56 - 20 * nominal + 0.25 * (P - 40)
    cycle = np.r_[0, np.cumsum(0.5 / period[1:] + 0.5 / period[:-1])]
    cycle -= cycle[steady]
    z = cycle * P
    j = np.floor(z).astype(int)
    cyc = v[j % len(v)] + (z - j)[:, None] * (v[(j + 1) % len(v)] - v[j % len(v)])
    k = cycle % 1
    q = np.tile(stand, (len(t), 1))
    q[:, 0] = x
    # Bound pelvis roll and yaw so inner/outer hip height bias does not
    # make the two legs compete for extension at transfer.
    cyc[:, 3] = 0.024 * np.tanh(cyc[:, 3] / 0.024)
    cyc[:, 1] = 0.085 * np.tanh(cyc[:, 1] / 0.085)
    q[:, 1] = w * cyc[:, 0]
    q[:, 2] += w * (0.589 - 0.003 * np.cos(4 * np.pi * k) - stand[2])
    q[:, 3:7] = R.from_euler("ZYX", cyc[:, 1:4] * w[:, None]).as_quat()[:, [3, 0, 1, 2]]
    q[:, 7:] += w[:, None] * (cyc[:, 4:] - stand[7:])
    limits = m.jnt_range[1:].copy()
    ankle = np.array(
        [m.joint(f"{side}_ankle_pitch_joint").id - 1 for side in ("left", "right")]
    )
    limits[ankle] = [-0.41999, 0.47999]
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
        offset = (1 - leg) * 0.5
        center = np.floor(cycle - offset) + offset
        r = cycle - center
        # Interpolate the same world-space anchor for every sample of stance.
        prev, nxt = [np.interp(c, cycle, t) for c in (center, center + 1)]
        width = 0.25 - 1.6 / period
        u = np.clip((r - width) / (1 - 2 * width), 0, 1)
        # Avoid jumping into a partial swing at the two static boundaries.
        mix = smooth(u) * smooth((t - start) / 10)
        mix = 1 - (1 - mix) * smooth((end - t) / 10)

        def placement(j):
            a = np.tile(base[leg], (len(j), 1))
            a[:, 0] += np.interp(j, t, x) + np.interp(j, t, w) * (-0.006 - base[leg, 0])
            a[:, 1] += np.interp(j, t, w) * ((1 - 2 * leg) * 0.078 - base[leg, 1])
            return a

        targets[:, leg] = (
            placement(prev) * (1 - mix[:, None]) + placement(nxt) * mix[:, None]
        )
        lift = np.sin(np.pi * u) ** 2
        targets[:, leg, 2] += w * (
            np.clip(0.082 + 0.015 * (cyc[:, 24 + 6 * leg] - 1.0), 0.078, 0.088) * lift
            + 0.010 * np.sin(np.pi * u) ** 2 * np.sin(2 * np.pi * u)
        )
        ramp = np.maximum(w, (np.interp(prev, t, w) + np.interp(nxt, t, w)) / 2)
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
    # Bound the nominal pelvis height by both legs' reach, retaining knee flexion.
    hip_ids = [m.body(side + "_hip_pitch_link").id for side in ("left", "right")]
    hip_local = d.xpos[hip_ids] - stand[:3]
    hip_local[:, 1] += [0.086, -0.086]
    hips = R.from_quat(q[:, [4, 5, 6, 3]]).as_matrix() @ hip_local.T
    delta = targets - q[:, None, :3] - hips.transpose(0, 2, 1)
    allowed = (
        targets[:, :, 2]
        - hips[:, 2, :]
        + np.sqrt(0.561**2 - (delta[:, :, :2] ** 2).sum(2))
    )
    # Maintain reach also on partial steps in acceleration and braking.
    q[:, 2] += np.minimum(1, 5 * w) * np.minimum(0, allowed.min(1) - q[:, 2])
    targetR = R.from_rotvec(rots.reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    J = np.zeros((2, 6, m.nv))
    cols = np.arange(m.nv - 12, m.nv).reshape(2, 6)
    for i in range(start + 1, end):
        q[i, [27, 33]] = np.maximum(q[i, [27, 33]], 0.35 * w[i])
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
        q[i, 2] -= feet(s, q[i]).min()
    # Keep high-speed exchanges intact across phase boundaries. Use
    # dual support for the first and last low-speed steps only.
    active = np.flatnonzero(w >= 0.62)
    air = ballistic(s, q, cycle, nominal, active[0], active[-1] + 1, limits)
    h = np.array([feet(s, f) for f in q])
    support = support_labels(np.round(h, 5))
    assert np.array_equal(air, ~support.any(1))
    assert np.all((q[:, 7 + ankle] >= -0.42) & (q[:, 7 + ankle] <= 0.48))
    assert np.allclose(q[0, 7:], q[-1, 7:])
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
        gate=np.where(t < start, 1.0, smooth((t - end + 30) / 30)),
        vx=vx,
        stride_phase=k,
        ballistic=air,
        run_mode=np.isin(phase, [1, 2]).astype("i1"),
        profile=np.full(len(t), list(PROFILES).index(profile), dtype="i1"),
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
    stand[7:] = 0.5 * (stand[7:] + stand[7 + perm] * sign)
    stand[2] -= feet(s, stand).min()


def build(job):
    source, idx, part, bounds, row, profile = job
    group = row["group"][0]
    with np.load(source / row["npz"]) as a:
        assert list(a["joint_names"]) == names and a["fps"].item() == 50
        q = np.c_[a["root_pos_w"], a["root_quat_w"], a["joint_pos"]].astype(float)
    data, y, P, n = generate(
        s,
        q,
        stand,
        perm,
        sign,
        bounds,
        group,
        idx + part + list(PROFILES).index(profile),
        profile,
    )
    mir = mirror_segment(data, perm, sign)
    result = []
    for suffix, d in [("", data), ("m", mir)]:
        key = f"jog_{idx:02d}_{part}_{profile}{suffix}"
        yy = dict(y, source=np.full(len(y["phase"]), idx))
        if suffix:
            # Collision meshes have slightly asymmetric soles. Re-ground
            # mirrored stance and interpolate corrections over each flight
            # to preserve the second difference of COM height.
            frames = np.c_[d["root_pos_w"], d["root_quat_w"], d["joint_pos"]]
            heights = np.array([feet(s, f) for f in frames])
            contacts = np.flatnonzero(~y["ballistic"])
            dz = np.interp(np.arange(len(frames)), contacts, -heights[contacts].min(1))
            d["root_pos_w"][:, 2] += dz
            d["root_lin_vel_w"][:, 2] = np.gradient(d["root_pos_w"][:, 2], 0.02)
            yy["support"] = support_labels(heights + dz[:, None])
            assert np.array_equal(~yy["support"].any(1), y["ballistic"])
        stats = measure(s, d, yy)
        rec = dict(
            key=key,
            source=row["npz"],
            group=group,
            source_edges=bounds,
            cycles_used=n,
            source_period=P,
            profile=profile,
            levels=PROFILES[profile],
            expanded=(idx, bounds[0]) in EXTRA,
            **stats,
        )
        result.append((rec, d, yy))
    if (
        stats["slip_p95"] >= 0.05
        or not 0.05 < stats["air"] < 0.22
        or stats["max_joint_speed"] >= 14.5
    ):
        print("CHECK", key, stats, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("E:/F1/resources/npz_data/筛选/OK/jog6_3db_umr"),
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets/jog_forward_v0.3"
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
    jobs = []
    for held in [False, True]:
        for i, plan in enumerate(p for p in plans(rows) if (p[0] in HELD) == held):
            for num, profile in enumerate(PROFILES):
                if num < 4 or num % 2 == i % 2:
                    jobs.append((args.source, *plan, profile))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        built = []
        for pair in pool.map(build, jobs):
            built.append(pair)
            if len(built) % 25 == 0:
                print(len(built), len(jobs), flush=True)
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
