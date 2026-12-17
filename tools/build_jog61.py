"""Build 50 Hz 6.1 high-flight in-place jog references (jog_inplace_v0.2).

Compared with 6.0 (jog_inplace_v0.1):
  1. Exchange flight uses a 0.050 s ballistic half-window (100 ms total,
     four 50 Hz air frames = 80 ms sampled, steady air ~20-22%); the pelvis
     follows a single-peak COM parabola (a = -9.81 m/s^2) instead of the old
     z.min() double bump, keeping the IK leg pose untouched;
  2. Support hysteresis is 5 / 10 mm instead of 2.5 / 4 mm;
  3. Every clip is physically mirrored left/right with the FK-verified F1-29
     mirror table, yielding 40 sequences (~31k frames) with 50/50 support;
  4. The stand pose is the left/right symmetrized SL46 deployment q0, and
     ankle pitch is clamped to the deployment range [-0.44, +0.48] rad.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d

from build_f1_walk_run_v02 import (
    build_perm_sign,
    mirror_segment,
    verify_mirror_fk_sample,
)
from build_jog60 import EXTRA, HELD, MAIN, WALK, align, feet, smooth
from check_f1_motion_dataset import DEFAULT_MODEL, FIELDS, Sole, hinge_names
from f1_umr_to_mjlab_npz import angular_velocity

ROOT = Path(__file__).resolve().parents[1]
STAND_PARAMS = ROOT / "czy/sm_exp/artifacts/exp_sm_f1_4.6/SL46/deploy_super_29_40k/params.yaml"

ARC_HALF_WIDTH_S = 0.050  # 100 ms ballistic window -> 4 sampled air frames
SUPPORT_ON_M = 0.005
SUPPORT_STAY_M = 0.010
GRAVITY = 9.81
DT = 0.02
AIR_CLEARANCE_OUTER_M = 0.0185  # d=1.5 frames (outer air samples)
AIR_CLEARANCE_INNER_M = 0.0210  # d=0.5 frames (inner air samples)
ANKLE_PITCH_LO = -0.44
ANKLE_PITCH_HI = 0.48


def symmetrize_pose(pose, names):
    """Average a pose with its mirror image about the world XZ plane."""
    perm, sign = build_perm_sign(names)
    mirrored = pose.copy()
    mirrored[1] *= -1.0
    mirrored[3:7] *= np.array([1.0, -1.0, 1.0, -1.0])
    mirrored[7:] = pose[7:][perm] * sign
    symmetric = 0.5 * (pose + mirrored)
    symmetric[3:7] /= np.linalg.norm(symmetric[3:7])
    return symmetric


def sl46_stand(sole, names):
    """Use the left/right symmetrized SL46 deployment stand pose."""
    joints = yaml.safe_load(STAND_PARAMS.read_text(encoding="utf-8"))["joints"]
    if [j["name"] for j in joints] != names:
        raise ValueError("SL46 and F1 joint order mismatch")
    pose = np.r_[0.0, 0.0, 0.60, 1.0, 0.0, 0.0, 0.0, [j["q0"] for j in joints]]
    pose = symmetrize_pose(pose, names)
    pose[2] -= feet(sole, pose).min()
    if feet(sole, pose).max() > 0.001:
        raise ValueError("SL46 stand does not have bilateral support")
    return pose


def flight_window(distance):
    """True for the four 50 Hz samples inside the 50 ms ballistic half-wing."""
    return distance * DT < ARC_HALF_WIDTH_S - 1e-9


def target_air_clearance(distance):
    """18.5 mm (d=1.5) to 21.0 mm (d=0.5) in the 18-22 mm band."""
    weight = np.clip((1.5 - distance) / 1.0, 0.0, 1.0)
    return AIR_CLEARANCE_OUTER_M + (AIR_CLEARANCE_INNER_M - AIR_CLEARANCE_OUTER_M) * weight


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_error(target, current):
    """World-frame rotation vector taking ``current`` to ``target`` (wxyz)."""
    conj = np.r_[current[0], -current[1:]] / np.dot(current, current)
    delta = quat_mul(target, conj)
    if delta[0] < 0:
        delta = -delta
    vector = delta[1:]
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        return np.zeros(3)
    return vector / norm * (2.0 * np.arctan2(norm, delta[0]))


def support_labels(h):
    """5 / 10 mm hysteresis support mask, shape (frames, 2 feet)."""
    support = np.empty_like(h, dtype=bool)
    state = h[0] <= SUPPORT_ON_M
    state[:] = True
    for k in range(len(h)):
        state = (h[k] <= SUPPORT_ON_M) | ((h[k] < SUPPORT_STAY_M) & state)
        support[k] = state
    support[:100] = True
    return support


def pose_metrics(sole, frame):
    """Relative foot heights (to root) and COM height offset (COM_z - root_z)."""
    heights = feet(sole, frame)
    rel = heights - frame[2]
    com = float(sole.data.subtree_com[0, 2]) - frame[2]
    return rel, com


def solve_leg_ik(sole, frame, target, ids, cols, jac_buf, ankle_qidx):
    m, d = sole.model, sole.data
    for _ in range(3):
        feet(sole, frame)
        for leg, body in enumerate(ids):
            mj.mj_jacBody(m, d, jac_buf[3 * leg : 3 * leg + 3], None, body)
        jac = jac_buf[:, cols]
        dq = jac.T @ np.linalg.solve(
            jac @ jac.T + 0.003 * np.eye(6), (target - d.xpos[ids]).ravel()
        )
        frame[np.array(cols) + 1] += np.clip(dq, -0.035, 0.035)
    frame[ankle_qidx] = np.clip(frame[ankle_qidx], ANKLE_PITCH_LO, ANKLE_PITCH_HI)


def leg_names(model):
    return [model.joint(k + 1).name for k in range(29)]


def solve_foot_pose_ik(sole, frame, target_pos, target_quat, bodies, leg_dofs, leg_qcols, ankle_qidx):
    """6-DOF-per-leg IK: ankle position + orientation, keeping the foot flat."""
    m, d = sole.model, sole.data
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    for _ in range(12):
        feet(sole, frame)
        worst = 0.0
        for leg, body in enumerate(bodies):
            mj.mj_jacBody(m, d, jacp, jacr, body)
            pos_err = target_pos[leg] - d.xpos[body]
            rot_err = quat_error(target_quat[leg], d.xquat[body])
            worst = max(worst, float(np.linalg.norm(pos_err)), float(np.linalg.norm(rot_err)))
            jac = np.vstack([jacp[:, leg_dofs[leg]], jacr[:, leg_dofs[leg]]])
            error = np.r_[pos_err, rot_err]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), error)
            frame[leg_qcols[leg]] += np.clip(dq, -0.08, 0.08)
        frame[ankle_qidx] = np.clip(frame[ankle_qidx], ANKLE_PITCH_LO, ANKLE_PITCH_HI)
        if worst < 1e-5:
            break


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
    # Estimate exchange frames from relative foot heights. Restrict flight to
    # short intervals around a verified crossing, preserving relative pose.
    sign = gaussian_filter1d(ref[:, 0] - ref[:, 1], 2.2, mode="wrap") < 0
    switches = np.flatnonzero(sign != np.roll(sign, 1))
    if len(switches) < 2 or np.diff(np.r_[switches, switches[0] + period]).min() < 9:
        raise ValueError(f"Non-alternating stride {switches}")
    delta = np.abs(np.arange(period)[:, None] - switches - 0.0 + 0.5)
    distance = np.minimum(delta, period - delta).min(1)
    air_cycle = flight_window(distance)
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
    m, d = sole.model, sole.data
    jac_buf = np.zeros((6, m.nv))
    cols = [
        k + 6
        for k in range(29)
        if any(x in m.joint(k + 1).name for x in ("_hip_", "_knee_", "_ankle_"))
    ]
    ankle_qidx = np.array(
        [
            7 + k
            for k in range(29)
            if m.joint(k + 1).name.endswith("_ankle_pitch_joint")
        ]
    )
    jnames = leg_names(m)
    leg_dofs = [
        [
            k + 6
            for k in range(29)
            if any(f"{side}_{part}" in jnames[k] for part in ("hip_", "knee_", "ankle_"))
        ]
        for side in ("left", "right")
    ]
    leg_qcols = [[dof + 1 for dof in dofs] for dofs in leg_dofs]

    # Pass 1: untucked IK solution for every frame in the active range.
    for a in range(start, end):
        k = (a - steady) % period
        target = base + w[a] * (targets[k] - base)
        solve_leg_ik(sole, q[a], target, ids, cols, jac_buf, ankle_qidx)

    # Build single-peak ballistic COM targets across each exchange block.
    # Boundaries are the two contact frames adjacent to every air block.
    blocks = []
    air_ks = np.flatnonzero(air_cycle)
    if len(air_ks):
        for s0 in [int(k) for k in air_ks if not air_cycle[(k - 1) % period]]:
            seq, k = [], s0
            while air_cycle[k]:
                seq.append(k)
                k = (k + 1) % period
                if len(seq) > period:
                    raise ValueError("Flight mask wraps the whole period")
            blocks.append(seq)
    if len(blocks) != len(switches):
        raise ValueError("Expected one air block per exchange")
    com_target = np.zeros(period)
    accel = -GRAVITY * DT**2  # discrete second difference of a ballistic COM
    for seq in blocks:
        n = len(seq) + 1
        b0, b1 = (seq[0] - 1) % period, (seq[-1] + 1) % period
        rel0, com0 = pose_metrics(sole, q[steady + b0])
        rel1, com1 = pose_metrics(sole, q[steady + b1])
        com_left = -rel0.min() + com0
        com_right = -rel1.min() + com1
        for j, k in enumerate(seq, start=1):
            ratio = j / n
            com_target[k] = (
                com_left
                + (com_right - com_left) * ratio
                + 0.5 * accel * j * (j - n)
            )

    # Pass 2: stance frames sit on the floor; air frames follow the single-peak
    # COM parabola. A flat-foot pose-preserving IK tuck lifts both feet to the
    # 18.5-21.0 mm clearance target without changing foot orientation.
    for a in range(start, end):
        k = (a - steady) % period
        if not (steady <= a < stop and air_cycle[k]):
            rel, _ = pose_metrics(sole, q[a])
            q[a, 2] = -rel.min()
            continue
        frame = q[a].copy()
        feet(sole, frame)
        base_pos = d.xpos[ids].copy()
        base_quat = d.xquat[ids].copy()
        desired = target_air_clearance(distance[k])
        rel, com = pose_metrics(sole, frame)
        root_z = com_target[k] - com
        if root_z + rel.min() >= desired - 1e-4:
            # Natural pose already gives enough clearance; never push a
            # nearly straight leg into hyperextension just to lower it.
            frame[2] = root_z
            q[a] = frame
            continue
        dz = 0.0
        for _ in range(5):
            if dz > 0.0:
                target_pos = base_pos + np.array([0.0, 0.0, dz])
                solve_foot_pose_ik(
                    sole, frame, target_pos, base_quat, ids, leg_dofs, leg_qcols, ankle_qidx
                )
            rel, com = pose_metrics(sole, frame)
            clearance = (com_target[k] - com) + rel.min()
            error = desired - clearance
            if abs(error) < 1e-4:
                break
            dz = max(0.0, dz + 0.8 * error)
        frame[2] = com_target[k] - com
        q[a] = frame

    h = np.array([feet(sole, f) for f in q])
    support = support_labels(h)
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
        "--output", type=Path, default=ROOT / "datasets/jog_inplace_v0.2"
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
    perm, sign = build_perm_sign(names)
    sole = Sole(DEFAULT_MODEL)
    stand = sl46_stand(sole, names)
    print("SL46 symmetrized q0", feet(sole, stand))
    clips, labels, keys, report = [], [], [], []
    orig_slices = {k: [] for k in FIELDS}
    mir_slices = {k: [] for k in FIELDS}
    air_clearances, steady_air_ratios = [], []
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
            mdata = mirror_segment(data, perm, sign)
            my = dict(
                phase=y["phase"],
                support=y["support"][:, ::-1].copy(),
                gate=y["gate"],
            )
            my_h = h[:, ::-1]
            for suffix, d, yy, hh in (
                ("", data, y, h),
                ("m", mdata, my, my_h),
            ):
                key = f"jog_{idx:02d}_{side}{suffix}"
                keys.append(key)
                yy["source"] = np.full(len(hh), idx)
                labels.append(yy)
                clips.append(d)
                np.savez(
                    out / "npz" / (key + ".npz"),
                    **d,
                    fps=np.array([50]),
                    joint_names=names,
                )
                steady = yy["phase"] == 2
                air = ~yy["support"].any(1)
                air_h = hh.min(1)[steady & air]
                air_clearances.append(air_h)
                steady_air_ratios.append(float(air[steady].mean()))
                stat = dict(
                    key=key,
                    source=path.name,
                    mirrored=bool(suffix),
                    frames=len(hh),
                    max_dq=float(abs(d["joint_vel"]).max()),
                    min_z=float(hh.min()),
                    air=float(air[steady].mean()),
                    air_clearance_median_mm=float(np.median(air_h) * 1000.0),
                )
                report.append(stat)
                print(
                    key,
                    stat["frames"],
                    round(stat["max_dq"], 2),
                    round(stat["air"], 3),
                    round(stat["air_clearance_median_mm"], 2),
                )
            for k in FIELDS:
                orig_slices[k].append(data[k])
                mir_slices[k].append(mdata[k])
    if len(keys) != 4 * len(MAIN + EXTRA):
        raise ValueError("Incomplete generation, check rejected cycles before packing")
    fk_err = verify_mirror_fk_sample(
        {k: np.concatenate(orig_slices[k], axis=0) for k in FIELDS},
        {k: np.concatenate(mir_slices[k], axis=0) for k in FIELDS},
    )
    print(f"mirror FK max error {fk_err:.3e} m")
    if fk_err >= 1e-3:
        raise ValueError(f"Mirror FK symmetry error too large: {fk_err}")
    if max(r["max_dq"] for r in report) > 14.5:
        raise ValueError("Joint velocity gate failed")
    if min(r["min_z"] for r in report) < -1e-4:
        raise ValueError("Floor penetration gate failed")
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
    all_support = np.concatenate([d["support"] for d in labels])
    air_h_all = np.concatenate(air_clearances)
    ankle_cols = [
        names.index("left_ankle_pitch_joint"),
        names.index("right_ankle_pitch_joint"),
    ]
    all_jp = np.concatenate([d["joint_pos"] for d in clips])
    summary = dict(
        clips=len(keys),
        frames=int(ends[-1]),
        duration_s=round(float(ends[-1]) / 50.0, 2),
        mirror_fk_max_err_m=float(fk_err),
        support_left_frames=int(all_support[:, 0].sum()),
        support_right_frames=int(all_support[:, 1].sum()),
        steady_air_ratio=float(np.mean(steady_air_ratios)),
        steady_air_clearance_median_mm=float(np.median(air_h_all) * 1000.0),
        steady_air_clearance_p10_mm=float(np.percentile(air_h_all, 10) * 1000.0),
        steady_air_clearance_p90_mm=float(np.percentile(air_h_all, 90) * 1000.0),
        max_single_joint_vel=float(max(r["max_dq"] for r in report)),
        ankle_pitch_min=float(all_jp[:, ankle_cols].min()),
        ankle_pitch_max=float(all_jp[:, ankle_cols].max()),
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                stand_pose="SL46-40k q0 left/right symmetrized",
                stand_params=STAND_PARAMS.relative_to(ROOT).as_posix(),
                arc_half_width_s=ARC_HALF_WIDTH_S,
                pelvis_z_model=f"single-peak ballistic COM parabola a=-{GRAVITY} m/s^2",
                air_clearance_target_m=[AIR_CLEARANCE_OUTER_M, AIR_CLEARANCE_INNER_M],
                support_hysteresis_m=[SUPPORT_ON_M, SUPPORT_STAY_M],
                ankle_pitch_clamp_rad=[ANKLE_PITCH_LO, ANKLE_PITCH_HI],
                main=MAIN,
                extra=EXTRA,
                validation=HELD,
                summary=summary,
                clips=report,
                status="high-flight mirrored candidates, pending dynamic tracking",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
