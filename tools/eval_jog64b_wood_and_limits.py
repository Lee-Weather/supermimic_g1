"""6.4b（468D 前向慢跑）全套 1 kHz 闭环验收：
1. 标称 3 种子 + combined 完整 82 s 起停序列（0.6→0→0.7→0→0.8→0→0.9→0，s101 录双视角腾空提示视频）；
2. 官方 6 项 0.80 m/s 硬件压力矩阵；
3. 实验室低摩擦木地板 & 磨损鞋底专项（μ = 0.35 / 0.25 全 82 s 起停 + μ = 0.20 极限滑），并同口径跑 6.3b 基线正面对比；
4. 全工况逐帧审计脚踝/腰部目标裁剪率（ankClip / lrollClip / lpitchClip）、脚踝 1 kHz 软墙介入率与并联 FK 裕度。
"""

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

STOP_GO_SCHEDULE = [
    ("WAIT", 2.0, 0.0),
    ("v0.60", 10.0, 0.60),
    ("z0.60", 10.0, 0.00),
    ("v0.70", 10.0, 0.70),
    ("z0.70", 10.0, 0.00),
    ("v0.80", 10.0, 0.80),
    ("z0.80", 10.0, 0.00),
    ("v0.90", 10.0, 0.90),
    ("z0.90", 10.0, 0.00),
]

SINGLE_0P80_SCHEDULE = [
    ("WAIT", 4.0, 0.0),
    ("v0.80", 20.0, 0.80),
    ("z0.80", 6.0, 0.00),
]


def max_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def quat_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def make_foot_friction_modifier(mu_slide: float, base_fn=None):
    """将 4 个足底碰撞体和地板接触的滑动摩擦设为 mu_slide，扭转摩擦同比缩放（与 6.4b 训练物理严格一致）。"""
    def _apply(model, jnames):
        if base_fn is not None:
            base_fn(model, jnames)
        spin_scale = max(0.25, mu_slide / 0.60)
        # MuJoCo 默认两接触体取 max(geom_friction)，因此同步设置 floor 与 4 个足底碰撞体确保真实等效摩擦 = mu_slide
        floor_id = model.geom("floor").id
        model.geom_friction[floor_id, 0] = mu_slide
        model.geom_friction[floor_id, 1] *= spin_scale
        for side in ("left", "right"):
            for part in ("pitch", "roll"):
                gid = model.geom(f"{side}_ankle_{part}_link_collision_0").id
                model.geom_friction[gid, 0] = mu_slide
                model.geom_friction[gid, 1] *= spin_scale
    return _apply


def run_sequence(
    bundle: Path,
    vid_dir: Path,
    tag: str,
    name: str,
    schedule: list[tuple[str, float, float]],
    seed: int,
    *,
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
    rt_accel_s = float(rl_cfg.get("rt_walk_conf", {}).get("accel_seconds", 0.0))

    ort_opts = ort.SessionOptions()
    ort_opts.intra_op_num_threads = 1
    ort_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str((bundle / params.get("policy_file", "super_29.onnx")).resolve()),
        ort_opts,
        providers=["CPUExecutionProvider"],
    )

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
    seg_bounds = []
    cur = 0
    for sname, dur_s, vx in schedule:
        n_t = int(round(dur_s * 1000))
        seg_bounds.append((cur, cur + n_t, sname, vx))
        cur += n_t
    total_ticks = pre_ticks + cur

    def pack_obs(ring, cmd):
        terms = np.split(ring, [3, 6, 35, 64], axis=1)
        return np.concatenate([t.ravel() for t in terms] + [cmd.astype(np.float32)])[None, :]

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
        cam.distance = 2.6
        cam.elevation = -14.0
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
    cmd_slewed = np.zeros(3, dtype=np.float64)
    cmd_slew_rate = np.array([0.50, 0.30, 0.50], dtype=np.float64)
    prev_cmd_q, prev_cmd_kp, prev_cmd_kd = stand_q.copy(), stand_kp.copy(), stand_kd.copy()

    fault = None
    fell = False
    lumbar_limit_ticks = 0
    seg_cursor = 0
    cur_air_run_ms = 0
    worst_ankle_arg = 0.0

    seg_data = {
        sname: dict(
            masks=[], dem=[], qfrc=[], vx=[], vy=[], wz=[], yaw=[], tilt=[], pz=[], lz=[], rz=[], ank_m=[],
            wall_ticks=0, total_ticks=0, infer_cnt=0, ank_clip=0, lroll_clip=0, lpitch_clip=0,
            max_abs_lr=0.0, max_ap=0.0, min_ap=0.0,
        )
        for sname, _, _ in schedule
    }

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
            cmd_slewed.fill(0.0)
            lumbar_limit_ticks = 0

        rt_idx = tick - pre_ticks
        cur_seg = "PRE_STAND"
        req_vx = 0.0
        if rt_idx >= 0:
            while seg_cursor + 1 < len(seg_bounds) and rt_idx >= seg_bounds[seg_cursor][1]:
                seg_cursor += 1
            _, _, cur_seg, req_vx = seg_bounds[seg_cursor]

        wall_now = False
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
                req = np.array([req_vx if handover_tick >= handover_steps else 0.0, 0.0, 0.0], dtype=np.float64)
                max_step = cmd_slew_rate / 50.0
                is_accel = abs(req[0]) > abs(cmd_slewed[0]) and (
                    cmd_slewed[0] == 0.0 or req[0] * cmd_slewed[0] >= 0.0
                )
                if is_accel and rt_accel_s > 0.0:
                    accel_step = abs(req[0]) / (rt_accel_s * 50.0)
                    cmd_slewed[0] += float(np.clip(req[0] - cmd_slewed[0], -accel_step, accel_step))
                elif is_accel and rt_accel_s <= 0.0:
                    cmd_slewed[0] = req[0]
                else:
                    cmd_slewed[0] += float(np.clip(req[0] - cmd_slewed[0], -max_step[0], max_step[0]))

                frame_obs = np.concatenate(
                    [g_pelvis, w_pelvis, q - q0, dq, last_action.astype(np.float64)]
                ).astype(np.float32)
                if hist_ring is None:
                    hist_ring = np.repeat(frame_obs[None, :], 5, axis=0)
                else:
                    hist_ring = np.concatenate([hist_ring[1:], frame_obs[None, :]], axis=0)
                obs_in = pack_obs(hist_ring, cmd_slewed)
                action_out = session.run(["actions"], {"obs": obs_in})[0][0]
                last_action = action_out.astype(np.float32, copy=True)
                raw_tgt = q0 + action_scale * action_out.astype(np.float64)
                tgt = np.clip(raw_tgt, lower, upper)
                tgt_before_guard = tgt.copy()
                tgt[la_p], tgt[la_r] = ankle_guard.clamp_target(tgt[la_p], tgt[la_r])
                tgt[ra_p], tgt[ra_r] = ankle_guard.clamp_target(tgt[ra_p], tgt[ra_r])
                if rt_idx >= 0:
                    sd_d = seg_data[cur_seg]
                    sd_d["infer_cnt"] += 1
                    ank_clipped = any(abs(raw_tgt[idx] - tgt[idx]) > 1e-6 for idx in (la_p, la_r, ra_p, ra_r))
                    if ank_clipped:
                        sd_d["ank_clip"] += 1
                    if abs(raw_tgt[lumb_idx[1]] - tgt_before_guard[lumb_idx[1]]) > 1e-6:
                        sd_d["lroll_clip"] += 1
                    if abs(raw_tgt[lumb_idx[2]] - tgt_before_guard[lumb_idx[2]]) > 1e-6:
                        sd_d["lpitch_clip"] += 1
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
                if abs(lp_w) + abs(lr_w) + abs(rp_w) + abs(rr_w) > 1e-6:
                    wall_now = True
                tau_raw[la_p] += lp_w
                tau_raw[la_r] += lr_w
                tau_raw[ra_p] += rp_w
                tau_raw[ra_r] += rr_w
            tau_app = np.clip(tau_raw, -effort_lim, effort_lim)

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
            v_body = R_base.T @ data.qvel[:3]
            sd_d = seg_data[cur_seg]
            sd_d["total_ticks"] += 1
            if wall_now:
                sd_d["wall_ticks"] += 1
            sd_d["max_abs_lr"] = max(sd_d["max_abs_lr"], abs(float(q[lumb_idx[1]])))
            sd_d["max_ap"] = max(sd_d["max_ap"], float(q[la_p]), float(q[ra_p]))
            sd_d["min_ap"] = min(sd_d["min_ap"], float(q[la_p]), float(q[ra_p]))
            sd_d["masks"].append(mask)
            sd_d["dem"].append(np.abs(tau_raw).astype(np.float32))
            sd_d["qfrc"].append(np.abs(data.qfrc_actuator[6:35]).astype(np.float32))
            sd_d["vx"].append(float(v_body[0]))
            sd_d["vy"].append(float(v_body[1]))
            sd_d["wz"].append(float(data.qvel[5]))
            sd_d["yaw"].append(quat_to_yaw(data.qpos[3:7]))
            sd_d["tilt"].append(tilt_deg)
            sd_d["pz"].append(float(data.qpos[2]))
            if rt_idx % 20 == 0:
                sd_d["lz"].append(min_z_mm(l_parts))
                sd_d["rz"].append(min_z_mm(r_parts))
                qfrc_cur = data.qfrc_actuator[6:35]
                _, _, ml = ankle_map.eval_and_map_torque(
                    float(q[la_p]), float(q[la_r]), float(qfrc_cur[la_p]), float(qfrc_cur[la_r]), True
                )
                _, _, mr = ankle_map.eval_and_map_torque(
                    float(q[ra_p]), float(q[ra_r]), float(qfrc_cur[ra_p]), float(qfrc_cur[ra_r]), False
                )
                if np.all(np.isfinite(ml)) and np.all(np.isfinite(mr)):
                    sd_d["ank_m"].append(float(np.abs(np.r_[ml, mr]).max()))

        if render_videos and rt_idx >= 0:
            if rt_idx % 20 == 0:
                pos = data.xpos[base_id]
                cam.lookat[:] = [float(pos[0]), float(pos[1]), 0.62]
                renderer.update_scene(data, camera=cam, scene_option=scene_opt)
                fr = renderer.render().copy()
                lz_now, rz_now = min_z_mm(l_parts), min_z_mm(r_parts)
                fr = sim.draw_flight_banner(fr, mask, lz_now, rz_now, cur_air_run_ms)
                lines = [
                    f"{tag} {name} [{cur_seg}]",
                    f"t={rt_idx/1000:5.2f}s  CMD vx={cmd_slewed[0]:+.2f}  ACT vx={v_body[0]:+.2f} m/s  x={data.qpos[0]:+.2f}m",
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
        cam_s.distance = 2.15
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

    out_segs = {}
    for sname, _, vx_cmd in schedule:
        d = seg_data[sname]
        if not d["masks"]:
            continue
        masks = np.array(d["masks"])
        dem = np.array(d["dem"])
        qfrc = np.array(d["qfrc"])
        is_run = sname.startswith("v")
        is_zero = sname.startswith("z")
        trim = 2000 if is_run and len(masks) > 3000 else (3000 if is_zero and len(masks) > 4000 else 0)
        m_st = masks[trim:]
        edges = np.flatnonzero(np.diff(np.r_[False, m_st == 0, False])).reshape(-1, 2)
        valid_ev = [
            int(j - i)
            for i, j in edges
            if i and j < len(m_st) and j - i >= 20 and (m_st[i - 1], m_st[j]) in ((1, 2), (2, 1))
        ]
        single = m_st[(m_st == 1) | (m_st == 2)]
        sw = int(np.count_nonzero(np.diff(single))) if len(single) > 1 else 0

        ld = dem[:, leg8_idx]
        gt100 = np.any(ld > 100.0, axis=1)
        bus_i2 = float(((qfrc / effort_lim[None, :]) ** 2).sum(axis=1).mean())
        peak_j = leg8_idx[int(np.argmax(ld.max(axis=0)))]

        ctrim = trim // 20
        lz = np.array(d["lz"][ctrim:]) if len(d["lz"]) > ctrim else np.array([0.0])
        rz = np.array(d["rz"][ctrim:]) if len(d["rz"]) > ctrim else np.array([0.0])
        bmin = np.minimum(lz, rz)
        yaws = np.unwrap(np.array(d["yaw"][trim:])) if len(d["yaw"]) > trim else np.array([0.0])
        dyaw_deg = float(math.degrees(yaws[-1] - yaws[0])) if len(yaws) > 1 else 0.0

        start_s, stop_s = 0.0, 0.0
        if is_run:
            first_off = np.flatnonzero(masks != 3)
            start_s = int(first_off[0]) / 1000.0 if len(first_off) else 99.0
        if is_zero:
            non3 = np.flatnonzero(masks != 3)
            stop_s = (int(non3[-1]) + 1) / 1000.0 if len(non3) else 0.0

        out_segs[sname] = dict(
            cmd_vx=vx_cmd,
            act_vx=float(np.mean(d["vx"][trim:])),
            dyaw_deg=dyaw_deg,
            valid_air_pct=100.0 * sum(valid_ev) / max(1, len(m_st)),
            all_air_pct=100.0 * float(np.mean(m_st == 0)),
            cadence=sw / max(0.001, len(m_st) / 1000.0),
            continuity=len(valid_ev) / max(1, sw),
            dbl_pct=100.0 * float(np.mean(m_st == 3)),
            min_lr_max_mm=float(bmin.max()),
            max_tilt_deg=float(np.max(d["tilt"])),
            post3s_tilt_max=float(np.max(d["tilt"][trim:])) if is_zero else 0.0,
            pelvis_z=float(np.median(d["pz"][trim:])),
            leg8_max=float(ld.max()),
            peak_joint=jnames[peak_j],
            gt100_ms=int(gt100.sum()),
            gt100_consec_ms=max_run(gt100),
            bus_i2=bus_i2,
            ank_m_max=float(max(d["ank_m"])) if d["ank_m"] else 0.0,
            ank_clip_pct=100.0 * d["ank_clip"] / max(1, d["infer_cnt"]),
            lroll_clip_pct=100.0 * d["lroll_clip"] / max(1, d["infer_cnt"]),
            lpitch_clip_pct=100.0 * d["lpitch_clip"] / max(1, d["infer_cnt"]),
            wall_pct=100.0 * d["wall_ticks"] / max(1, d["total_ticks"]),
            max_abs_lr=d["max_abs_lr"],
            max_ap=d["max_ap"],
            min_ap=d["min_ap"],
            start_s=start_s,
            stop_s=stop_s,
        )
    ok = (not fell) and (fault is None)
    return dict(name=name, seed=seed, ok=ok, fell=fell, fault=fault, worst_ankle_arg=worst_ankle_arg, segments=out_segs)


def print_table(res: dict) -> None:
    print(
        f"\n=== {res['name']} (seed={res['seed']}) | {'PASS' if res['ok'] else 'FAIL'} | "
        f"fault={res['fault'] or 'NONE'} | maxArg={res['worst_ankle_arg']:.3f} ===",
        flush=True,
    )
    print(
        f"  {'seg':6s} {'vx':>5s} {'dyaw':>6s} {'air%':>6s} {'cad':>5s} {'cont':>5s} {'minZ':>5s} {'tilt':>5s} "
        f"{'leg8':>6s} {'>100(c)':>9s} {'busI2':>6s} {'ankClp':>6s} {'lrClp':>6s} {'wall%':>5s} {'detail'}",
        flush=True,
    )
    for sn, s in res["segments"].items():
        if sn == "WAIT":
            continue
        detail = (
            f"stop={s['stop_s']:.2f}s p3={s['post3s_tilt_max']:.1f}°"
            if sn.startswith("z")
            else f"start={s['start_s']:.2f}s {s['peak_joint']}"
        )
        print(
            f"  {sn:6s} {s['act_vx']:5.2f} {s['dyaw_deg']:+5.1f}° {s['valid_air_pct']:6.2f} {s['cadence']:5.2f} "
            f"{s['continuity']*100:4.0f}% {s['min_lr_max_mm']:5.1f} {s['max_tilt_deg']:5.1f} {s['leg8_max']:6.1f} "
            f"{s['gt100_ms']:4d}({s['gt100_consec_ms']:3d}) {s['bus_i2']:6.3f} "
            f"{s['ank_clip_pct']:5.1f}% {s['lroll_clip_pct']:5.1f}% {s['wall_pct']:5.1f} {detail}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "czy/sm_exp/artifacts/exp_sm_f1_6/6.4b/deploy_80k")
    parser.add_argument("--baseline", type=Path, default=ROOT / "czy/sm_exp/artifacts/exp_sm_f1_6/6.3b/deploy_80k")
    parser.add_argument("--tag", type=str, default="jog64b_80k")
    args = parser.parse_args()

    bundle = args.bundle
    sim_dir = bundle / "sim"
    vid_dir = bundle / "videos"
    sim_dir.mkdir(exist_ok=True)
    vid_dir.mkdir(exist_ok=True)

    summary = {"6.4b": {}, "6.3b_wood_baseline": {}}

    # 1. 6.4b 完整 82 s 起停序列（标称 3 种子 + combined + 木地板 μ=0.35 / μ=0.25）
    sweep_runs = [
        ("stop_go_nom_s101", STOP_GO_SCHEDULE, 101, 1.5, 0.0, 0, None, True),
        ("stop_go_nom_s202", STOP_GO_SCHEDULE, 202, 1.5, 0.0, 0, None, False),
        ("stop_go_nom_s303", STOP_GO_SCHEDULE, 303, 1.5, 0.0, 0, None, False),
        ("stop_go_combined", STOP_GO_SCHEDULE, 101, 1.5, 3.5, 2, st_mod.PROFILES["combined"].apply, False),
        ("stop_go_wood_mu035", STOP_GO_SCHEDULE, 101, 1.5, 0.0, 0, make_foot_friction_modifier(0.35), False),
        ("stop_go_wood_mu025", STOP_GO_SCHEDULE, 101, 1.5, 0.0, 0, make_foot_friction_modifier(0.25), True),
    ]
    for rname, sched, sd, ps, pb, dms, mfn, rv in sweep_runs:
        res = run_sequence(
            bundle, vid_dir, args.tag, rname, sched, sd,
            pre_stand_s=ps, pitch_bias_deg=pb, delay_ms=dms, configure_model=mfn, render_videos=rv,
        )
        summary["6.4b"][rname] = res
        print_table(res)

    # 2. 6.4b 0.80 m/s 单速段：官方 6 项硬件压测 + 极限滑木地板 μ=0.20 + 木地板+combined 叠加
    stress_runs = [
        ("stress_legs058", 1.5, 0.0, st_mod.Profile(leg=0.58).apply),
        ("stress_waist075", 1.5, 0.0, st_mod.Profile(lumbar_pitch=0.75).apply),
        ("stress_ank+005", 1.5, 0.0, st_mod.Profile(ankle_ref_rad=+0.05).apply),
        ("policy_ank-005", 0.05, 0.0, st_mod.Profile(ankle_ref_rad=-0.05).apply),
        ("stress_hard_contact", 1.5, 3.5, st_mod.PROFILES["hard_contact"].apply),
        ("stress_leg056_ank+050", 1.5, 3.5, st_mod.Profile(0.56, 0.75, +0.05).apply),
        ("stress_wood_mu020", 1.5, 0.0, make_foot_friction_modifier(0.20)),
        ("stress_wood030_combined", 1.5, 3.5, make_foot_friction_modifier(0.30, st_mod.PROFILES["combined"].apply)),
    ]
    print("\n=== 6.4b 0.80 m/s Hardware + Low-Friction Stress Matrix ===", flush=True)
    print(
        f"  {'case':24s} {'ok':>4s} {'vx':>5s} {'air%':>6s} {'cad':>5s} {'cont':>5s} {'tilt':>5s} "
        f"{'leg8':>6s} {'>100(c)':>9s} {'busI2':>6s} {'ankClp':>6s} {'lrClp':>6s} {'wall%':>5s} {'detail'}",
        flush=True,
    )
    for cname, ps, pb, mfn in stress_runs:
        res = run_sequence(
            bundle, vid_dir, args.tag, cname, SINGLE_0P80_SCHEDULE, 101,
            pre_stand_s=ps, pitch_bias_deg=pb, delay_ms=2, configure_model=mfn, render_videos=False,
        )
        summary["6.4b"][cname] = res
        s = res["segments"]["v0.80"]
        extra = res["fault"] if res["fault"] else s["peak_joint"]
        print(
            f"  {cname:24s} {'PASS' if res['ok'] else 'FAIL':>4s} {s['act_vx']:5.2f} {s['valid_air_pct']:6.2f} "
            f"{s['cadence']:5.2f} {s['continuity']*100:4.0f}% {s['max_tilt_deg']:5.1f} {s['leg8_max']:6.1f} "
            f"{s['gt100_ms']:4d}({s['gt100_consec_ms']:3d}) {s['bus_i2']:6.3f} "
            f"{s['ank_clip_pct']:5.1f}% {s['lroll_clip_pct']:5.1f}% {s['wall_pct']:5.1f} {extra}",
            flush=True,
        )

    # 3. 同口径 6.3b 基线在低摩擦木地板（μ=0.35 / 0.25 / 0.20 / wood030+combined）及标称限位裁剪正面 PK
    if (args.baseline / "super_29.onnx").is_file():
        print("\n=== 6.3b Baseline Head-to-Head (Nominal / Wood μ=0.35 / 0.25 / 0.20 / wood030+combined) ===", flush=True)
        base_runs = [
            ("63b_nom_s101", STOP_GO_SCHEDULE, 101, 1.5, 0.0, 0, None),
            ("63b_wood_mu035", STOP_GO_SCHEDULE, 101, 1.5, 0.0, 0, make_foot_friction_modifier(0.35)),
            ("63b_wood_mu025", STOP_GO_SCHEDULE, 101, 1.5, 0.0, 0, make_foot_friction_modifier(0.25)),
            ("63b_wood_mu020", SINGLE_0P80_SCHEDULE, 101, 1.5, 0.0, 2, make_foot_friction_modifier(0.20)),
            ("63b_wood030_combined", SINGLE_0P80_SCHEDULE, 101, 1.5, 3.5, 2, make_foot_friction_modifier(0.30, st_mod.PROFILES["combined"].apply)),
        ]
        for bname, sched, sd, ps, pb, dms, mfn in base_runs:
            res = run_sequence(
                args.baseline, vid_dir, "jog63b_80k", bname, sched, sd,
                pre_stand_s=ps, pitch_bias_deg=pb, delay_ms=dms, configure_model=mfn, render_videos=False,
            )
            summary["6.3b_wood_baseline"][bname] = res
            print_table(res)

    out_json = sim_dir / f"eval_{args.tag}_wood_and_limits_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
