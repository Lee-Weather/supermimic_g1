"""生成 50 Hz 6.4 护机低腾空原地小跑参考数据集（datasets/jog_inplace_v0.3）。

相比 6.1/6.2/6.3 使用的 jog_inplace_v0.2（固定 4 帧 = 80 ms / 20.3% 腾空 / 18.5–21.0 mm 净空）：
  1. 腾空窗口精准收窄为对称 3 帧（60 ms 采样 / 80 ms 弹道边界跨度，稳态腾空约 14.5%–15.5%），
     映射至 1 kHz 物理仿真正好落在 10%–14% 肉眼可见且低负载的护机甜点；
  2. 保持严格单峰质心弹道抛物线（COM_az = -9.81 m/s²），净空目标下调至 11.0 mm（外侧 2 帧）
     → 13.5 mm（中心峰帧），较 v0.2 降低 ~38%，显著减小起跳与着地冲击；
  3. 滞回支撑标签适配收紧为 4 / 8 mm，确保 3 帧腾空块完整标为 air；
  4. 双踝 Pitch 钳位收紧至 [-0.42, +0.44] rad（远离并联脚踝 FK 边界），并内建全量
     ankle_f1.yaml 闭链硬件 FK 0 OOB 验表与弹道加速度门禁；
  5. 完整保留 SL46-40k 对称站姿与 50/50 物理左右镜像（40 条训练 + 4 条隔离验证）。
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import mujoco as mj
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from build_f1_walk_run_v02 import (
    build_perm_sign,
    mirror_segment,
    verify_mirror_fk_sample,
)
from build_jog60 import EXTRA, HELD, MAIN, WALK, align, feet, smooth
from build_jog61 import (
    GRAVITY,
    DT,
    STAND_PARAMS,
    leg_names,
    pose_metrics,
    quat_error,
    sl46_stand,
)
from check_f1_motion_dataset import DEFAULT_MODEL, FIELDS, Sole, hinge_names
from eval_f1_45_acceptance import ParallelAnkleTransmission
from f1_umr_to_mjlab_npz import angular_velocity
import replay_f1_rt_deploy_sim as sim

# 6.4 护机低腾空核心参数：对称 3 帧（[-1, 0, +1] = 60 ms，总边界跨度 80 ms）
AIR_HALF_FRAMES = 1  # distance in {0, 1} -> 3 帧腾空块
SUPPORT_ON_M = 0.004
SUPPORT_STAY_M = 0.008
AIR_CLEARANCE_OUTER_M = 0.0110  # d=1 帧（外侧两帧）
AIR_CLEARANCE_INNER_M = 0.0135  # d=0 帧（中心峰帧）
ANKLE_PITCH_LO = -0.42
ANKLE_PITCH_HI = 0.44


def flight_window_3f(distance: np.ndarray) -> np.ndarray:
    """对称 3 帧腾空窗口：距换脚中心帧距离 <= 1 帧（共 3 帧 = 60 ms）。"""
    return distance <= AIR_HALF_FRAMES + 1e-9


def target_air_clearance_3f(distance: float) -> float:
    """中心峰帧 13.5 mm、外侧两帧 11.0 mm 的低腾空护机净空曲线。"""
    weight = float(np.clip(1.0 - distance, 0.0, 1.0))
    return AIR_CLEARANCE_OUTER_M + (AIR_CLEARANCE_INNER_M - AIR_CLEARANCE_OUTER_M) * weight


def support_labels_v03(h: np.ndarray) -> np.ndarray:
    """4 / 8 mm 滞回支撑标签，shape = (frames, 2 feet)。"""
    support = np.empty_like(h, dtype=bool)
    state = np.ones(2, dtype=bool)
    for k in range(len(h)):
        state = (h[k] <= SUPPORT_ON_M) | ((h[k] < SUPPORT_STAY_M) & state)
        support[k] = state
    support[:100] = True
    return support


def solve_leg_ik_v03(sole, frame, target, ids, cols, jac_buf, ankle_qidx):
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


def solve_foot_pose_ik_v03(sole, frame, target_pos, target_quat, bodies, leg_dofs, leg_qcols, ankle_qidx):
    """每腿 6-DOF 平脚位姿 IK（保持脚底姿态不变，温和微收脚至目标低腾空净空）。"""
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


def generate_v03(sole, raw, stand, cadence, side):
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

    m, d = sole.model, sole.data
    feet(sole, stand)
    ids = [m.body(x + "_ankle_roll_link").id for x in ("left", "right")]
    base = d.xpos[ids].copy()
    ref = np.array([feet(sole, f) for f in segment])
    sign = gaussian_filter1d(ref[:, 0] - ref[:, 1], 2.2, mode="wrap") < 0
    switches = np.flatnonzero(sign != np.roll(sign, 1))
    if len(switches) < 2 or np.diff(np.r_[switches, switches[0] + period]).min() < 9:
        raise ValueError(f"Non-alternating stride {switches}")
    # 整数中心距：distance=0 为换脚中心峰帧，distance=1 为两侧起跳/下落帧（共 3 帧）
    delta = np.abs(np.arange(period)[:, None] - switches)
    distance = np.minimum(delta, period - delta).min(1)
    air_cycle = flight_window_3f(distance)

    anchors = []
    for frame in segment:
        feet(sole, frame)
        anchors.append(d.xpos[ids].copy())
    anchors = np.array(anchors)
    targets = anchors.copy()
    for leg in range(2):
        low = (sign == (leg == 0)) & (distance >= 2)
        weight = gaussian_filter1d(low.astype(float), 2, mode="wrap")
        locked = gaussian_filter1d(
            anchors[:, leg, :2] * low[:, None], 2, axis=0, mode="wrap"
        )
        targets[:, leg, :2] += weight[:, None] * (
            locked / np.maximum(weight[:, None], 1e-9) - anchors[:, leg, :2]
        )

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
            if any(f"{side_n}_{part}" in jnames[k] for part in ("hip_", "knee_", "ankle_"))
        ]
        for side_n in ("left", "right")
    ]
    leg_qcols = [[dof + 1 for dof in dofs] for dofs in leg_dofs]

    # Pass 1：全活动段支点锁定 IK
    for a in range(start, end):
        k = (a - steady) % period
        target = base + w[a] * (targets[k] - base)
        solve_leg_ik_v03(sole, q[a], target, ids, cols, jac_buf, ankle_qidx)

    # 构造每个 3 帧腾空块的严格弹道 COM 抛物线目标（COM_az = -9.81 m/s²）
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
    accel = -GRAVITY * DT**2
    for seq in blocks:
        assert len(seq) == 3, f"Expected 3-frame flight block, got {len(seq)}"
        n = len(seq) + 1  # n = 4 (80 ms 总跨度)
        b0, b1 = (seq[0] - 1) % period, (seq[-1] + 1) % period
        rel0, com0 = pose_metrics(sole, q[steady + b0])
        rel1, com1 = pose_metrics(sole, q[steady + b1])
        com_left = -rel0.min() + com0
        com_right = -rel1.min() + com1
        for j_step, k in enumerate(seq, start=1):
            ratio = j_step / n
            com_target[k] = (
                com_left
                + (com_right - com_left) * ratio
                + 0.5 * accel * j_step * (j_step - n)
            )

    # Pass 2：支撑帧贴地；腾空 3 帧严格跟踪弹道质心并将双脚温和微收至 11.0–13.5 mm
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
        desired = target_air_clearance_3f(float(distance[k]))
        rel, com = pose_metrics(sole, frame)
        root_z = com_target[k] - com
        if root_z + rel.min() >= desired - 1e-4:
            frame[2] = root_z
            q[a] = frame
            continue
        dz = 0.0
        for _ in range(6):
            if dz > 0.0:
                target_pos = base_pos + np.array([0.0, 0.0, dz])
                solve_foot_pose_ik_v03(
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

    # 校验所有 3 帧腾空块内部质心垂直加速度严格满足 -9.81 m/s²
    com_az_errs = []
    for a in range(steady + 1, stop - 1):
        k = (a - steady) % period
        if air_cycle[k]:
            _, c_prev = pose_metrics(sole, q[a - 1])
            _, c_cur = pose_metrics(sole, q[a])
            _, c_next = pose_metrics(sole, q[a + 1])
            az = ((q[a + 1, 2] + c_next) - 2.0 * (q[a, 2] + c_cur) + (q[a - 1, 2] + c_prev)) / (DT**2)
            com_az_errs.append(abs(az + GRAVITY))

    h = np.array([feet(sole, f) for f in q])
    support = support_labels_v03(h)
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
        float(max(com_az_errs)) if com_az_errs else 0.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("E:/F1/resources/npz_data/筛选/OK/jog6_3db_umr"),
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets/jog_inplace_v0.3"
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
    max_com_az_err = 0.0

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
            data, y, h, az_err = generate_v03(sole, raw, stand, float(r["cadence"]), side)
            max_com_az_err = max(max_com_az_err, az_err)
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
            for k in FIELDS:
                orig_slices[k].append(data[k])
                mir_slices[k].append(mdata[k])

    assert len(keys) == 4 * len(MAIN + EXTRA), f"Expected 40 clips, got {len(keys)}"
    fk_err = verify_mirror_fk_sample(
        {k: np.concatenate(orig_slices[k], axis=0) for k in FIELDS},
        {k: np.concatenate(mir_slices[k], axis=0) for k in FIELDS},
    )
    assert fk_err < 1e-3, f"Mirror FK error too large: {fk_err}"
    assert max(r["max_dq"] for r in report) <= 14.5, "Joint velocity gate failed"
    assert min(r["min_z"] for r in report) >= -1e-4, "Floor penetration gate failed"
    assert max_com_az_err < 0.05, f"Ballistic COM_az error too large: {max_com_az_err}"

    # 全量 3.1 万帧并联脚踝硬件 FK 验收（ankle_f1.yaml）
    ankle_trans = ParallelAnkleTransmission(sim.ANKLE_YAML)
    la_p, la_r = names.index("left_ankle_pitch_joint"), names.index("left_ankle_roll_joint")
    ra_p, ra_r = names.index("right_ankle_pitch_joint"), names.index("right_ankle_roll_joint")
    all_jp = np.concatenate([d["joint_pos"] for d in clips])
    worst_arg = 0.0
    min_margin = 9.0
    oob_count = 0
    for row in all_jp:
        for is_l, pi, ri in ((True, la_p, la_r), (False, ra_p, ra_r)):
            ang, arg, margin = ankle_trans._ik_angles_and_limits(float(row[pi]), float(row[ri]), is_l)
            worst_arg = max(worst_arg, arg)
            min_margin = min(min_margin, margin)
            if ang is None or margin < 0.0:
                oob_count += 1
    assert oob_count == 0, f"Parallel ankle FK OOB count={oob_count}"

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
    ankle_cols = [la_p, ra_p]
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
        max_com_az_err_m_s2=float(max_com_az_err),
        max_single_joint_vel=float(max(r["max_dq"] for r in report)),
        ankle_pitch_min=float(all_jp[:, ankle_cols].min()),
        ankle_pitch_max=float(all_jp[:, ankle_cols].max()),
        ankle_fk_max_arg=float(worst_arg),
        ankle_fk_min_margin_rad=float(min_margin),
        ankle_fk_oob=int(oob_count),
    )
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                dataset="jog_inplace_v0.3",
                stand_pose="SL46-40k q0 left/right symmetrized",
                stand_params=STAND_PARAMS.relative_to(ROOT).as_posix(),
                flight_frames_per_step=3,
                flight_duration_ms=60,
                pelvis_z_model=f"single-peak ballistic COM parabola a=-{GRAVITY} m/s^2",
                air_clearance_target_m=[AIR_CLEARANCE_OUTER_M, AIR_CLEARANCE_INNER_M],
                support_hysteresis_m=[SUPPORT_ON_M, SUPPORT_STAY_M],
                ankle_pitch_clamp_rad=[ANKLE_PITCH_LO, ANKLE_PITCH_HI],
                main=MAIN,
                extra=EXTRA,
                validation=HELD,
                summary=summary,
                clips=report,
                status="low-flight 3-frame ballistic dataset verified (0 OOB, -9.81 m/s^2)",
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n=== jog_inplace_v0.3 GENERATION & AUDIT SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:34s}: {v}")
    print("ALL jog_inplace_v0.3 GATES PASSED!")


if __name__ == "__main__":
    main()
