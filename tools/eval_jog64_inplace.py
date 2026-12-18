"""6.4（469D 原地低腾空小跑）12 场 1 kHz 闭环验收（标称 5 种子 + 官方 7 项硬件压测）与双视角腾空提示视频录制。"""

import argparse
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import eval_f1_45_acceptance as acc
import replay_f1_rt_deploy_sim as sim
import stress_f1_rt_overload as st_mod


def max_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def analyze_window(masks: np.ndarray, lz: np.ndarray, rz: np.ndarray) -> dict:
    edges = np.flatnonzero(np.diff(np.r_[False, masks == 0, False])).reshape(-1, 2)
    valid_ev = [
        int(j - i)
        for i, j in edges
        if i and j < len(masks) and j - i >= 20 and (masks[i - 1], masks[j]) in ((1, 2), (2, 1))
    ]
    single = masks[(masks == 1) | (masks == 2)]
    sw = int(np.count_nonzero(np.diff(single))) if len(single) > 1 else 0
    bmin = np.minimum(lz, rz) if len(lz) else np.array([0.0])
    return dict(
        valid_air_pct=100.0 * sum(valid_ev) / max(1, len(masks)),
        all_air_pct=100.0 * float(np.mean(masks == 0)),
        cadence=sw / max(0.001, len(masks) / 1000.0),
        swaps=sw,
        continuity=len(valid_ev) / max(1, sw),
        dbl_pct=100.0 * float(np.mean(masks == 3)),
        min_lr_max_mm=float(bmin.max()),
        min_lr_gt5_pct=100.0 * float(np.mean(bmin > 5.0)),
        min_lr_gt10_pct=100.0 * float(np.mean(bmin > 10.0)),
    )


def run_inplace_case(
    bundle: Path,
    vid_dir: Path,
    tag: str,
    name: str,
    seed: int,
    *,
    wait_s: float = 4.0,
    jog_s: float = 30.0,
    stop_s: float = 6.0,
    pre_stand_s: float = 1.5,
    pitch_bias_deg: float = 0.0,
    delay_ms: int = 0,
    configure_model=None,
    render_videos: bool = False,
) -> dict:
    model, jnames = sim.build_f1_torque_model(sim.DEFAULT_XML, timestep=0.001)
    if configure_model is not None:
        configure_model(model, jnames)
    data = mujoco.MjData(model)
    foot_parts = sim.collect_foot_meshes(model)
    l_parts = [(gid, v) for gid, v in foot_parts if model.geom(gid).name.startswith("left_")]
    r_parts = [(gid, v) for gid, v in foot_parts if model.geom(gid).name.startswith("right_")]

    rl_cfg = yaml.safe_load(sim.RL_X1_YAML.read_text(encoding="utf-8"))
    params = yaml.safe_load((bundle / "params.yaml").read_text(encoding="utf-8"))
    q0 = np.array([j["q0"] for j in params["joints"]], dtype=np.float64)
    action_scale = np.array([j["action_scale"] for j in params["joints"]], dtype=np.float64)
    kp_s29 = np.array([j["kp"] for j in params["joints"]], dtype=np.float64)
    kd_s29 = np.array([j["kd"] for j in params["joints"]], dtype=np.float64)
    effort_lim = np.array([j["effort_limit"] for j in params["joints"]], dtype=np.float64)
    lower = np.array([j["min_position"] for j in params["joints"]], dtype=np.float64)
    upper = np.array([j["max_position"] for j in params["joints"]], dtype=np.float64)
    la_p, la_r = jnames.index("left_ankle_pitch_joint"), jnames.index("left_ankle_roll_joint")
    ra_p, ra_r = jnames.index("right_ankle_pitch_joint"), jnames.index("right_ankle_roll_joint")
    leg8_idx = [i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n]
    lumb_idx = [
        jnames.index("lumbar_yaw_joint"),
        jnames.index("lumbar_roll_joint"),
        jnames.index("lumbar_pitch_joint"),
    ]
    stand_q, stand_kp, stand_kd = sim.load_pd_stand_profile(rl_cfg, jnames)

    lguard_cfg = rl_cfg["controllers"]["super_29"].get("lumbar_guard_conf", {})
    l_roll_lim = lguard_cfg.get("roll_limit", [-0.31, 0.295])
    l_pitch_lim = lguard_cfg.get("pitch_limit", [-0.22, 0.75])
    l_debounce = max(1, int(round(float(lguard_cfg.get("debounce_ms", 50.0)))))
    l_ret_vel = float(lguard_cfg.get("return_vel_rad_s", 0.10))

    ort_opts = ort.SessionOptions()
    ort_opts.intra_op_num_threads = 1
    ort_opts.inter_op_num_threads = 1
    policy_path = (bundle / params.get("policy_file", "jog_61.onnx")).resolve()
    session = ort.InferenceSession(str(policy_path), ort_opts, providers=["CPUExecutionProvider"])

    floor_id = model.geom("floor").id
    foot_bits = {
        model.geom(f"{side}_ankle_{j}_link_collision_0").id: bit
        for side, bit in (("left", 1), ("right", 2))
        for j in ("roll", "pitch")
    }

    sim.place_on_floor(model, data, foot_parts, stand_q, z_guess=0.60)
    mujoco.mj_forward(model, data)

    acc_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_accel")])
    gyro_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_gyro")])
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    gravity_filter = sim.Super29GravityFilterPy(kp=1.0, accel_sigma=0.8, gravity_norm=9.81)
    ankle_guard = sim.Super29AnkleGuardPy(enabled=True, wall_kp=300.0, wall_kd=12.0)
    ankle_hw = sim.AnkleHardwareMonitor(sim.ANKLE_YAML)
    ankle_map = acc.ParallelAnkleTransmission(sim.ANKLE_YAML)
    rng = np.random.default_rng(seed)
    R_imu_bias = sim.rot_y(math.radians(pitch_bias_deg))

    pre_ticks = int(round(pre_stand_s * 1000))
    wait_ticks = int(round(wait_s * 1000))
    jog_ticks = int(round(jog_s * 1000))
    stop_ticks = int(round(stop_s * 1000))
    total_ticks = pre_ticks + wait_ticks + jog_ticks + stop_ticks

    def pack_obs(ring, goal4):
        terms = np.split(ring, [3, 6, 35, 64], axis=1)
        return np.concatenate([t.ravel() for t in terms] + [goal4.astype(np.float32)])[None, :]

    def min_z_mm(parts):
        m = 9.0
        for gid, v in parts:
            R = data.geom_xmat[gid].reshape(3, 3)
            p = data.geom_xpos[gid]
            z = float((v @ R[2, :]).min() + p[2])
            if z < m:
                m = z
        return m * 1000.0

    renderer = None
    hud_frames, side_qpos = [], []
    if render_videos:
        scene_opt = mujoco.MjvOption()
        scene_opt.geomgroup[:] = 0
        scene_opt.geomgroup[1] = 1
        scene_opt.geomgroup[2] = 1
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 2.45
        cam.elevation = -13.0
        cam.azimuth = 135.0
        renderer = mujoco.Renderer(model, height=480, width=640)

    mode = "pd_stand"
    handover_steps = 200
    handover_tick = 0
    s29_tick = 0
    s29_started = False
    hist_ring = None
    last_action = np.zeros(29, dtype=np.float32)
    target_s29 = q0.copy()
    pending_target = None
    prev_cmd_q, prev_cmd_kp, prev_cmd_kd = stand_q.copy(), stand_kp.copy(), stand_kd.copy()

    fault = None
    fell = False
    lumbar_limit_ticks = 0
    cur_air_run_ms = 0
    worst_ankle_arg = 0.0
    jog_start_xy = None

    jog_masks, stop_masks = [], []
    jog_dem, jog_qfrc = [], []
    jog_tilt, stop_tilt = [], []
    jog_pz, jog_xy, jog_yaw = [], [], []
    jog_lz, jog_rz, jog_ank_m = [], [], []
    ank_clip_cnt = 0
    lroll_clip_cnt = 0
    infer_cnt = 0

    for tick in range(total_ticks):
        q = data.qpos[7:36].copy()
        dq = data.qvel[6:35].copy()
        gyro_true = data.sensordata[gyro_adr : gyro_adr + 3].copy()
        accel_true = data.sensordata[acc_adr : acc_adr + 3].copy()
        gyro_meas = gyro_true + rng.normal(0.0, 0.004, size=3)
        accel_meas = accel_true + rng.normal(0.0, 0.06, size=3)
        if pitch_bias_deg != 0.0:
            accel_meas = R_imu_bias.T @ accel_meas
        g_torso = gravity_filter.update(gyro_meas, accel_meas, 0.001)

        if tick == pre_ticks:
            mode = "super_29"
            handover_tick = 0
            s29_tick = 0
            s29_started = False
            hist_ring = None
            last_action.fill(0.0)
            lumbar_limit_ticks = 0

        rt_idx = tick - pre_ticks
        if rt_idx < 0:
            phase = "PRE_STAND"
            run_mode = 0.0
        elif rt_idx < wait_ticks:
            phase = "WAIT"
            run_mode = 0.0
        elif rt_idx < wait_ticks + jog_ticks:
            phase = "JOG"
            run_mode = 1.0
            if jog_start_xy is None:
                jog_start_xy = data.qpos[:2].copy()
        else:
            phase = "STOP"
            run_mode = 0.0

        if mode == "pd_stand":
            tau_raw = stand_kp * (stand_q - q) - stand_kd * dq
            tau_app = np.clip(tau_raw, -effort_lim, effort_lim)
        else:
            qy, qr, qp = q[lumb_idx[0]], q[lumb_idx[1]], q[lumb_idx[2]]
            dqy, dqr, dqp = dq[lumb_idx[0]], dq[lumb_idx[1]], dq[lumb_idx[2]]
            R_yaw = sim.rot_z(qy)
            R_yr = R_yaw @ sim.rot_x(-qr)
            R_t2p = R_yr @ sim.rot_y(qp)
            w_rel = (
                np.array([0.0, 0.0, dqy])
                + R_yaw @ np.array([-dqr, 0.0, 0.0])
                + R_yr @ np.array([0.0, dqp, 0.0])
            )
            g_pelvis = R_t2p @ g_torso
            w_pelvis = R_t2p @ gyro_meas - w_rel

            if fault is None:
                lr_q, lr_dq = q[lumb_idx[1]], dq[lumb_idx[1]]
                lp_q, lp_dq = q[lumb_idx[2]], dq[lumb_idx[2]]
                lr_b = (lr_q <= l_roll_lim[0] and lr_dq < l_ret_vel) or (
                    lr_q >= l_roll_lim[1] and lr_dq > -l_ret_vel
                )
                lp_b = (lp_q <= l_pitch_lim[0] and lp_dq < l_ret_vel) or (
                    lp_q >= l_pitch_lim[1] and lp_dq > -l_ret_vel
                )
                lumbar_limit_ticks = lumbar_limit_ticks + 1 if (lr_b or lp_b) else 0
                if lumbar_limit_ticks >= l_debounce:
                    fault = "ZERO_EFFORT(lumbar_limit)"
                elif -g_pelvis[2] < math.cos(0.60):
                    fault = "PASSIVE_DAMPING(tilt>34.4deg)"

            if fault is None and s29_tick == 0:
                frame_obs = np.concatenate(
                    [g_pelvis, w_pelvis, q - q0, dq, last_action.astype(np.float64)]
                ).astype(np.float32)
                if hist_ring is None:
                    hist_ring = np.repeat(frame_obs[None, :], 5, axis=0)
                else:
                    hist_ring = np.concatenate([hist_ring[1:], frame_obs[None, :]], axis=0)
                goal4 = np.array([0.0, 0.0, 0.0, run_mode if handover_tick >= handover_steps else 0.0], dtype=np.float32)
                obs_in = pack_obs(hist_ring, goal4)
                action_out = session.run(["actions"], {"obs": obs_in})[0][0]
                last_action = action_out.astype(np.float32, copy=True)
                raw_tgt = q0 + action_scale * action_out.astype(np.float64)
                tgt = np.clip(raw_tgt, lower, upper)
                if phase == "JOG":
                    infer_cnt += 1
                    if any(abs(raw_tgt[idx] - tgt[idx]) > 1e-6 for idx in (la_p, la_r, ra_p, ra_r)):
                        ank_clip_cnt += 1
                    if abs(raw_tgt[lumb_idx[1]] - tgt[lumb_idx[1]]) > 1e-6:
                        lroll_clip_cnt += 1
                tgt[la_p], tgt[la_r] = ankle_guard.clamp_target(tgt[la_p], tgt[la_r])
                tgt[ra_p], tgt[ra_r] = ankle_guard.clamp_target(tgt[ra_p], tgt[ra_r])
                pending_target = tgt

            if fault is None and pending_target is not None and s29_tick == delay_ms:
                target_s29 = pending_target
                pending_target = None
                s29_started = True
            s29_tick = (s29_tick + 1) % 20

            if fault is not None:
                tau_raw = np.zeros(29) if fault.startswith("ZERO_EFFORT") else -kd_s29 * dq
            elif not s29_started:
                tau_raw = prev_cmd_kp * (prev_cmd_q - q) - prev_cmd_kd * dq
            else:
                blend = min(1.0, (handover_tick + 1) / handover_steps)
                handover_tick = min(handover_tick + 1, handover_steps)
                q_cmd = (1.0 - blend) * prev_cmd_q + blend * target_s29
                kp_cmd = (1.0 - blend) * prev_cmd_kp + blend * kp_s29
                kd_cmd = (1.0 - blend) * prev_cmd_kd + blend * kd_s29
                tau_raw = kp_cmd * (q_cmd - q) - kd_cmd * dq
                lp_w, lr_w = ankle_guard.soft_wall_torque(q[la_p], dq[la_p], q[la_r], dq[la_r])
                rp_w, rr_w = ankle_guard.soft_wall_torque(q[ra_p], dq[ra_p], q[ra_r], dq[ra_r])
                tau_raw[la_p] += lp_w
                tau_raw[la_r] += lr_w
                tau_raw[ra_p] += rp_w
                tau_raw[ra_r] += rr_w
            tau_app = np.clip(tau_raw, -effort_lim, effort_lim)

        # 并联脚踝硬件 FK 越表/奇异保护（与真机 DCU 一致）
        l_arg, l_margin = ankle_hw.eval_ankle(q[la_p], q[la_r], is_left=True)
        r_arg, r_margin = ankle_hw.eval_ankle(q[ra_p], q[ra_r], is_left=False)
        cur_arg = max(l_arg, r_arg)
        cur_margin = min(l_margin, r_margin)
        if rt_idx >= 0:
            worst_ankle_arg = max(worst_ankle_arg, cur_arg)
            if fault is None and (cur_arg >= 0.999 or cur_margin < 0.0):
                fault = "ZERO_EFFORT(ankle_fk_oob)"
                tau_app = np.zeros(29)

        data.ctrl[:] = tau_app
        mujoco.mj_step(model, data)

        R_base = data.xmat[base_id].reshape(3, 3)
        tilt_deg = math.degrees(math.acos(float(np.clip(R_base[2, 2], -1.0, 1.0))))
        if data.qpos[2] < 0.35 or tilt_deg > 55.0:
            fell = True

        mask = 0
        if rt_idx >= 0:
            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 == floor_id and g2 in foot_bits:
                    mask |= foot_bits[g2]
                elif g2 == floor_id and g1 in foot_bits:
                    mask |= foot_bits[g1]
            cur_air_run_ms = (cur_air_run_ms + 1) if mask == 0 else 0

            if phase == "JOG":
                jog_masks.append(mask)
                jog_dem.append(np.abs(tau_raw).astype(np.float32))
                jog_qfrc.append(np.abs(data.qfrc_actuator[6:35]).astype(np.float32))
                jog_tilt.append(tilt_deg)
                jog_pz.append(float(data.qpos[2]))
                jog_xy.append(data.qpos[:2].copy())
                jog_yaw.append(quat_to_yaw(data.qpos[3:7]))
                if rt_idx % 20 == 0:
                    jog_lz.append(min_z_mm(l_parts))
                    jog_rz.append(min_z_mm(r_parts))
                    qfrc_cur = data.qfrc_actuator[6:35]
                    _, _, ml = ankle_map.eval_and_map_torque(
                        float(q[la_p]), float(q[la_r]), float(qfrc_cur[la_p]), float(qfrc_cur[la_r]), True
                    )
                    _, _, mr = ankle_map.eval_and_map_torque(
                        float(q[ra_p]), float(q[ra_r]), float(qfrc_cur[ra_p]), float(qfrc_cur[ra_r]), False
                    )
                    if np.all(np.isfinite(ml)) and np.all(np.isfinite(mr)):
                        jog_ank_m.append(float(np.abs(np.r_[ml, mr]).max()))
            elif phase == "STOP":
                stop_masks.append(mask)
                stop_tilt.append(tilt_deg)

        if render_videos and rt_idx >= 0:
            if rt_idx % 20 == 0:
                pos = data.xpos[base_id]
                cam.lookat[:] = [float(pos[0]), float(pos[1]), 0.60]
                renderer.update_scene(data, camera=cam, scene_option=scene_opt)
                fr = renderer.render().copy()
                lz_now, rz_now = min_z_mm(l_parts), min_z_mm(r_parts)
                fr = sim.draw_flight_banner(fr, mask, lz_now, rz_now, cur_air_run_ms)
                drift_now = (
                    float(np.linalg.norm(data.qpos[:2] - jog_start_xy)) if jog_start_xy is not None else 0.0
                )
                lines = [
                    f"{tag} Inplace Low-Flight Jog [{phase}] run_mode={int(run_mode)}",
                    f"t={rt_idx/1000:5.2f}s  Drift={drift_now:4.2f}m  L/R={lz_now:4.1f}/{rz_now:4.1f}mm",
                    f"PelvisZ={data.qpos[2]:.3f}m  Tilt={tilt_deg:4.1f}deg  Fault={fault or 'NONE'}",
                ]
                accent = (40, 220, 120) if mask == 0 else (70, 170, 255)
                hud_frames.append(sim.draw_hud(fr, lines, accent))
            if rt_idx % 40 == 0:
                side_qpos.append((data.qpos.copy(), mask, min_z_mm(l_parts), min_z_mm(r_parts), cur_air_run_ms))

    if render_videos and hud_frames:
        p_hud = vid_dir / f"{tag}_{name}_oblique_hud.mp4"
        sim.write_video(p_hud, hud_frames, fps=50)
        cam_s = mujoco.MjvCamera()
        cam_s.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_s.distance = 2.05
        cam_s.elevation = -6.0
        cam_s.azimuth = 90.0
        side_frames = []
        for qp, smask, slz, srz, sair_ms in side_qpos:
            data.qpos[:] = qp
            mujoco.mj_forward(model, data)
            pos = data.xpos[base_id]
            cam_s.lookat[:] = [float(pos[0]), float(pos[1]), 0.56]
            renderer.update_scene(data, camera=cam_s, scene_option=scene_opt)
            sfr = renderer.render().copy()
            side_frames.append(sim.draw_flight_banner(sfr, smask, slz, srz, sair_ms))
        p_side = vid_dir / f"{tag}_{name}_side_clean.mp4"
        sim.write_video(p_side, side_frames, fps=25)
        print(f"Rendered videos:\n  HUD : {p_hud}\n  SIDE: {p_side}", flush=True)

    jm = np.array(jog_masks)
    jlz = np.array(jog_lz)
    jrz = np.array(jog_rz)
    full_w = analyze_window(jm, jlz, jrz)
    # 末 10 s 稳态窗口（直接检验是否掉入 6.3-80k 单脚定身吸引子）
    tail_ms = min(10000, len(jm))
    tail_c = tail_ms // 20
    tail_w = analyze_window(jm[-tail_ms:], jlz[-tail_c:], jrz[-tail_c:])

    dem = np.array(jog_dem)
    qfrc = np.array(jog_qfrc)
    ld = dem[:, leg8_idx]
    gt100 = np.any(ld > 100.0, axis=1)
    peak_j = leg8_idx[int(np.argmax(ld.max(axis=0)))]
    bus_i2 = float(((qfrc / effort_lim[None, :]) ** 2).sum(axis=1).mean())

    xy_arr = np.array(jog_xy)
    dxy = xy_arr - xy_arr[0:1]
    drift_max_m = float(np.linalg.norm(dxy, axis=1).max())
    drift_end_m = float(np.linalg.norm(dxy[-1]))
    yaws = np.unwrap(np.array(jog_yaw))
    dyaw_deg = float(math.degrees(yaws[-1] - yaws[0]))

    first_off = np.flatnonzero(jm != 3)
    start_s = int(first_off[0]) / 1000.0 if len(first_off) else 99.0
    sm = np.array(stop_masks)
    non3 = np.flatnonzero(sm != 3)
    stop_s_val = (int(non3[-1]) + 1) / 1000.0 if len(non3) else 0.0
    post3s_tilt = float(np.max(stop_tilt[3000:])) if len(stop_tilt) > 3000 else float(np.max(stop_tilt or [0.0]))

    ok = (not fell) and (fault is None)
    return dict(
        name=name,
        seed=seed,
        ok=ok,
        fell=fell,
        fault=fault,
        jog_s=jog_s,
        valid_air_pct=full_w["valid_air_pct"],
        all_air_pct=full_w["all_air_pct"],
        cadence=full_w["cadence"],
        tail10s_cadence=tail_w["cadence"],
        tail10s_air_pct=tail_w["valid_air_pct"],
        continuity=full_w["continuity"],
        dbl_pct=full_w["dbl_pct"],
        min_lr_max_mm=full_w["min_lr_max_mm"],
        min_lr_gt5_pct=full_w["min_lr_gt5_pct"],
        min_lr_gt10_pct=full_w["min_lr_gt10_pct"],
        drift_max_m=drift_max_m,
        drift_end_m=drift_end_m,
        dx_end=float(dxy[-1, 0]),
        dy_end=float(dxy[-1, 1]),
        dyaw_deg=dyaw_deg,
        max_tilt_deg=float(np.max(jog_tilt)),
        pelvis_z=float(np.median(jog_pz)),
        start_s=start_s,
        stop_s=stop_s_val,
        post3s_tilt_max=post3s_tilt,
        leg8_max=float(ld.max()),
        peak_joint=jnames[peak_j],
        gt100_ms=int(gt100.sum()),
        gt100_consec_ms=max_run(gt100),
        bus_i2=bus_i2,
        ank_m_max=float(max(jog_ank_m)) if jog_ank_m else 0.0,
        worst_ankle_arg=worst_ankle_arg,
        ank_clip_pct=100.0 * ank_clip_cnt / max(1, infer_cnt),
        lroll_clip_pct=100.0 * lroll_clip_cnt / max(1, infer_cnt),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=ROOT / "czy/sm_exp/artifacts/exp_sm_f1_6/6.4/deploy_80k",
    )
    parser.add_argument("--tag", type=str, default="jog64_80k")
    args = parser.parse_args()

    bundle = args.bundle
    sim_dir = bundle / "sim"
    vid_dir = bundle / "videos"
    sim_dir.mkdir(exist_ok=True)
    vid_dir.mkdir(exist_ok=True)

    cases = [
        # 5 颗标称种子（30 s 持续原地跑 + 6 s 停跑；s101 录制双视角腾空提示视频）
        ("nom_s101", 101, 30.0, 1.5, 0.0, 0, None, True),
        ("nom_s202", 202, 30.0, 1.5, 0.0, 0, None, False),
        ("nom_s303", 303, 30.0, 1.5, 0.0, 0, None, False),
        ("nom_s404", 404, 30.0, 1.5, 0.0, 0, None, False),
        ("nom_s505", 505, 30.0, 1.5, 0.0, 0, None, False),
        # 7 项官方硬件压力矩阵（20 s 持续原地跑 + 6 s 停跑）
        ("stress_legs058", 101, 20.0, 1.5, 0.0, 2, st_mod.Profile(leg=0.58).apply, False),
        ("stress_waist075", 101, 20.0, 1.5, 0.0, 2, st_mod.Profile(lumbar_pitch=0.75).apply, False),
        ("stress_ank+005", 101, 20.0, 1.5, 0.0, 2, st_mod.Profile(ankle_ref_rad=+0.05).apply, False),
        ("policy_ank-005", 101, 20.0, 0.05, 0.0, 2, st_mod.Profile(ankle_ref_rad=-0.05).apply, False),
        ("stress_combined", 101, 20.0, 1.5, 3.5, 2, st_mod.PROFILES["combined"].apply, False),
        ("stress_hard_contact", 101, 20.0, 1.5, 3.5, 2, st_mod.PROFILES["hard_contact"].apply, False),
        ("stress_leg056_ank+050", 101, 20.0, 1.5, 3.5, 2, st_mod.Profile(0.56, 0.75, +0.05).apply, False),
    ]

    print(
        f"{'case':22s} {'ok':>4s} {'air%':>6s} {'t10A%':>6s} {'cad':>5s} {'t10C':>5s} {'cont':>5s} "
        f"{'minZ':>5s} {'drift':>6s} {'tilt':>5s} {'leg8':>6s} {'>100(c)':>9s} {'busI2':>6s} {'ankM':>5s} {'detail'}",
        flush=True,
    )
    summary = {}
    for cname, sd, js, ps, pb, dms, mfn, rv in cases:
        res = run_inplace_case(
            bundle,
            vid_dir,
            args.tag,
            cname,
            sd,
            jog_s=js,
            pre_stand_s=ps,
            pitch_bias_deg=pb,
            delay_ms=dms,
            configure_model=mfn,
            render_videos=rv,
        )
        summary[cname] = res
        detail = res["fault"] if res["fault"] else f"stop={res['stop_s']:.2f}s/p3={res['post3s_tilt_max']:.1f}° {res['peak_joint']}"
        print(
            f"{cname:22s} {'PASS' if res['ok'] else 'FAIL':>4s} {res['valid_air_pct']:6.2f} {res['tail10s_air_pct']:6.2f} "
            f"{res['cadence']:5.2f} {res['tail10s_cadence']:5.2f} {res['continuity']*100:4.0f}% "
            f"{res['min_lr_max_mm']:5.1f} {res['drift_max_m']:5.2f}m {res['max_tilt_deg']:5.1f} "
            f"{res['leg8_max']:6.1f} {res['gt100_ms']:4d}({res['gt100_consec_ms']:3d}) {res['bus_i2']:6.3f} {res['ank_m_max']:5.1f} {detail}",
            flush=True,
        )

    out_json = sim_dir / f"eval_{args.tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
