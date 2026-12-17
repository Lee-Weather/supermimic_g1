#!/usr/bin/env python3
"""F1_weilai super_29 按下 RT 键真机等效 MuJoCo 闭环仿真与视频录制脚本。

严格对齐 F1_weilai 部署链路的 1 kHz 控制循环与 50 Hz ONNX 策略推理：
  1. 初始在 pd_stand 站立保持 1.5 s（此时上位机门控重力估计器已在后台持续收敛）；
  2. 在 t_rt 时刻模拟按下手柄 RT 键，触发 /super_29_mode 并执行 200 ms 线性命令交接；
  3. 按 Super29RtWalk 状态机依次执行：
       Waiting (5.0 s, cmd=0) -> Forward (5.0 s, cmd=vx) -> Settling (8.0 s, cmd=0)
     - 优化后（after）：门控 accel+gyro 重力估计 + 并联脚踝耦合包络与 1 kHz 软墙 + 稳态保持 super_29；
     - 优化前（before）：带 -4.0° 假横滚偏置的 DCU 四元数 + 无脚踝软墙 + 8 s 后自动切回开环 pd_stand。
  4. 同步监测 ankle_f1.yaml 精确并联脚踝曲柄奇异度 |arg| 与 FK 查表边界余量，
     以及腰部 10 tick 限位保护与最大倾角保护。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_f1_velocity_local import (  # noqa: E402
    ACTUATOR_SPECS_BY_PROFILE,
    DEFAULT_XML,
    FOOT_GEOM_RE,
    collect_foot_meshes,
    match_spec,
    place_on_floor,
    quat_mat,
)

DEPLOY_ROOT = REPO / "czy/deploy/F1_weilai/src/module"
RL_X1_YAML = DEPLOY_ROOT / "control_module/cfg/rl_x1.yaml"
ANKLE_YAML = DEPLOY_ROOT / "dcu_driver_module/cfg/ankle_f1.yaml"


def resolve_super29_policy(rl_cfg: dict, model_override: str | None = None) -> tuple[str, Path, Path]:
    """按 rl_x1.yaml 的 active_model + models（或命令行 --model 覆盖）解析 ONNX 与 params 路径。"""
    s29 = rl_cfg["controllers"]["super_29"]
    if "models" in s29 and ("active_model" in s29 or model_override is not None):
        chosen = model_override if model_override is not None else str(s29["active_model"])
        models = s29["models"]
        if chosen not in models:
            raise ValueError(f"未知 super_29 模型版本 '{chosen}'，可选: {list(models.keys())}")
        rel_params = models[chosen]["params_file"]
        rel_policy = models[chosen]["policy_file"]
    else:
        chosen = model_override or "default"
        rel_params = s29["params_file"]
        rel_policy = s29["onnx_conf"]["policy_file"]
    # 将安装期路径 cfg/control_module/... 映射回源码树 control_module/...
    def _to_src(rel: str) -> Path:
        prefix = "cfg/"
        return DEPLOY_ROOT / (rel[len(prefix):] if rel.startswith(prefix) else rel)

    return chosen, _to_src(rel_policy), _to_src(rel_params)


# 保持向后兼容的模块级默认路径（指向当前 rl_x1.yaml 的 active_model）
_, POLICY_ONNX, PARAMS_YAML = resolve_super29_policy(
    yaml.safe_load(RL_X1_YAML.read_text(encoding="utf-8"))
)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def gravity_to_pitch_roll_deg(g: np.ndarray) -> tuple[float, float]:
    """重力投影向量 g_b（直立时 [0,0,-1]）转俯仰/横滚角 [deg]。"""
    pitch = math.degrees(math.atan2(float(g[0]), float(-g[2])))
    roll = math.degrees(math.atan2(float(-g[1]), float(-g[2])))
    return pitch, roll


class Super29GravityFilterPy:
    """与 C++ super29_imu_filter.h 逐行等价的上位机门控 Mahony 重力估计器。"""

    def __init__(self, kp: float = 1.0, accel_sigma: float = 0.8, gravity_norm: float = 9.81) -> None:
        self.kp = kp
        self.accel_sigma = accel_sigma
        self.gravity_norm = gravity_norm
        self.initialized = False
        self.g = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def update(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> np.ndarray:
        a_norm = float(np.linalg.norm(accel))
        accel_usable = math.isfinite(a_norm) and a_norm > 1.0
        if not self.initialized:
            if accel_usable:
                self.g = -accel / a_norm
                self.initialized = True
            return self.g.copy()

        if dt <= 0.0:
            return self.g.copy()

        omega_eff = gyro.copy()
        if accel_usable:
            g_acc = -accel / a_norm
            delta = a_norm - self.gravity_norm
            gate = math.exp(-0.5 * (delta / self.accel_sigma) ** 2)
            kp_eff = self.kp * gate
            omega_eff = omega_eff - kp_eff * np.cross(self.g, g_acc)

        w_norm = float(np.linalg.norm(omega_eff))
        theta = w_norm * dt
        if theta > 1e-12:
            axis = omega_eff / w_norm
            c, s = math.cos(theta), math.sin(theta)
            self.g = (
                self.g * c
                - np.cross(axis, self.g) * s
                + axis * (float(np.dot(axis, self.g)) * (1.0 - c))
            )
        gn = float(np.linalg.norm(self.g))
        if gn > 1e-6:
            self.g /= gn
        return self.g.copy()


class Super29AnkleGuardPy:
    """与 C++ super29_ankle_guard.h 逐行等价的脚踝宽松目标限幅与 1 kHz 实测耦合软墙。"""

    def __init__(self, enabled: bool = True, wall_kp: float = 300.0, wall_kd: float = 12.0) -> None:
        self.enabled = enabled
        self.pitch_min = -0.45
        self.pitch_max = 0.50
        self.roll_abs_max = 0.40
        self.wall_roll_abs = 0.24
        self.wall_pitch_min = -0.40
        self.wall_pitch_max = 0.44
        self.wall_kp = wall_kp
        self.wall_kd = wall_kd

    def clamp_target(self, pitch: float, roll: float) -> tuple[float, float]:
        if not self.enabled:
            return pitch, roll
        pitch = float(np.clip(pitch, self.pitch_min, self.pitch_max))
        roll = float(np.clip(roll, -self.roll_abs_max, self.roll_abs_max))
        return pitch, roll

    def soft_wall_torque(
        self, q_pitch: float, dq_pitch: float, q_roll: float, dq_roll: float
    ) -> tuple[float, float]:
        if not self.enabled:
            return 0.0, 0.0
        tau_pitch = 0.0
        tau_roll = 0.0
        if q_roll > self.wall_roll_abs:
            pen = q_roll - self.wall_roll_abs
            tau_roll -= self.wall_kp * pen + self.wall_kd * max(0.0, dq_roll)
        elif q_roll < -self.wall_roll_abs:
            pen = -self.wall_roll_abs - q_roll
            tau_roll += self.wall_kp * pen + self.wall_kd * max(0.0, -dq_roll)

        abs_roll = abs(q_roll)
        coupled_lo = -0.50 + 0.60 * abs_roll
        coupled_hi = 0.56 - 0.70 * abs_roll
        pitch_lo = max(self.wall_pitch_min, coupled_lo)
        pitch_hi = min(self.wall_pitch_max, coupled_hi)
        roll_sign = 1.0 if q_roll > 0.0 else (-1.0 if q_roll < 0.0 else 0.0)

        if q_pitch < pitch_lo:
            pen = pitch_lo - q_pitch
            outward_vel = (
                -dq_pitch + 0.60 * roll_sign * dq_roll
                if coupled_lo > self.wall_pitch_min
                else -dq_pitch
            )
            force = self.wall_kp * pen + self.wall_kd * max(0.0, outward_vel)
            tau_pitch += force
            if coupled_lo > self.wall_pitch_min and roll_sign != 0.0:
                tau_roll -= 0.60 * roll_sign * force
        elif q_pitch > pitch_hi:
            pen = q_pitch - pitch_hi
            outward_vel = (
                dq_pitch + 0.70 * roll_sign * dq_roll
                if coupled_hi < self.wall_pitch_max
                else dq_pitch
            )
            force = self.wall_kp * pen + self.wall_kd * max(0.0, outward_vel)
            tau_pitch -= force
            if coupled_hi < self.wall_pitch_max and roll_sign != 0.0:
                tau_roll -= 0.70 * roll_sign * force

        return tau_pitch, tau_roll


class AnkleHardwareMonitor:
    """严格基于 ankle_f1.yaml 评估并联脚踝曲柄奇异度 |arg| 与 FK 查表余量。"""

    def __init__(self, ankle_yaml: Path) -> None:
        cfg = yaml.safe_load(ankle_yaml.read_text(encoding="utf-8"))
        origin = np.array(cfg["table"]["motor_origin_rad"], dtype=np.float64)
        step = float(cfg["table"]["motor_step_rad"])
        rows, cols = int(cfg["table"]["rows"]), int(cfg["table"]["columns"])
        self.m_min = origin
        self.m_max = origin + np.array([rows - 1, cols - 1], dtype=np.float64) * step
        self.right_geom = cfg["right_geometry"]

    def eval_ankle(self, q_pitch: float, q_roll: float, is_left: bool) -> tuple[float, float]:
        """返回 (max_abs_arg, min_fk_table_margin_rad)；越界时 margin < 0 或 arg >= 1。"""
        # 左脚踝与右脚踝在 FK 查表中严格镜像：left_q = (q5, -q6)
        q5 = q_pitch
        q6 = -q_roll if is_left else q_roll
        c5, s5 = math.cos(q5), math.sin(q5)
        c6, s6 = math.cos(q6), math.sin(q6)
        max_arg = 0.0
        min_margin = 9.0
        for k, br in enumerate(self.right_geom):
            p0 = br["foot_attachment"]
            y = c6 * p0[1] - s6 * p0[2]
            z = s6 * p0[1] + c6 * p0[2]
            p = np.array([c5 * p0[0] + s5 * z, y, -s5 * p0[0] + c5 * z], dtype=np.float64)
            m = np.array(br["motor_center"], dtype=np.float64)
            dx, dy, dz = p[0] - m[0], p[1] - m[1], m[2] - p[2]
            r, rod = float(br["radius"]), float(br["rod_length"])
            a, c = 2.0 * r * dy, 2.0 * r * dz
            rhs = rod * rod - dx * dx - dy * dy - dz * dz - r * r
            rho = math.hypot(a, c)
            arg = rhs / rho
            max_arg = max(max_arg, abs(arg))
            if abs(arg) >= 1.0:
                return max_arg, -1.0
            theta = math.atan2(a, c) + float(br["assembly_sign"]) * math.acos(arg)
            ang = ((theta - float(br["zero_angle"])) / float(br["motor_direction"]) + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            min_margin = min(min_margin, ang - self.m_min[k], self.m_max[k] - ang)
        return max_arg, min_margin


def build_f1_torque_model(xml_path: Path, timestep: float = 0.001) -> tuple[mujoco.MjModel, list[str]]:
    """构建 1 kHz 力矩驱动 MuJoCo 模型（物理参数与 identified 完全一致，并添加胸部 IMU 位点）。"""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 10
    spec.option.ls_iterations = 40
    spec.option.impratio = 1.0

    # 蓝灰棋盘格反光地面与定向光
    tex = spec.add_texture()
    tex.name = "groundplane_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = np.array([0.18, 0.27, 0.38])
    tex.rgb2 = np.array([0.09, 0.14, 0.22])
    tex.mark = mujoco.mjtMark.mjMARK_EDGE
    tex.markrgb = np.array([0.45, 0.55, 0.68])
    tex.width = 512
    tex.height = 512

    mat = spec.add_material()
    mat.name = "groundplane_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane_tex"
    mat.texuniform = True
    mat.texrepeat = np.array([2.0, 2.0], dtype=np.float32)
    mat.reflectance = 0.18

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = np.array([0.0, 0.0, 0.05])
    floor.material = "groundplane_mat"
    floor.group = 2
    floor.contype = 1
    floor.conaffinity = 1
    floor.friction = np.array([1.0, 0.005, 0.0001])

    light = spec.worldbody.add_light()
    light.name = "sun_light"
    light.pos = np.array([2.0, -2.0, 4.0])
    light.dir = np.array([-0.4, 0.4, -1.0])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.castshadow = True
    light.diffuse = np.array([0.75, 0.75, 0.75], dtype=np.float32)
    light.specular = np.array([0.25, 0.25, 0.25], dtype=np.float32)

    # 碰撞配置（与训练环境完全一致）
    for geom in spec.geoms:
        if "_collision" in geom.name:
            geom.contype = 0
            geom.conaffinity = 1
            if FOOT_GEOM_RE.fullmatch(geom.name):
                geom.condim = 3
                geom.priority = 1
                geom.friction = np.array([0.6, 0.005, 0.0001])
            else:
                geom.condim = 1
                geom.priority = 0

    # 在 lumbar_pitch_link 上挂载与 base_link 零位坐标系对齐的前胸 IMU 传感器位点
    torso_body = spec.body("lumbar_pitch_link")
    # lumbar_pitch_link 在零位相对 base_link 的四元数：
    # q_yaw(1,0,0,0) * q_roll(0.5,0.5,-0.5,-0.5) * q_pitch(0.7071,0,0.7071,0)
    # 旋转矩阵列向量为 base 轴在 lumbar_pitch_link 局部系中的表达，取其共轭即把 site 对齐回 base_link。
    q_r = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64)
    q_p = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0], dtype=np.float64)
    R_lp0 = quat_mat(q_r) @ quat_mat(q_p)
    R_site = R_lp0.T
    site_quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(site_quat, R_site.reshape(9))

    chest_site = torso_body.add_site()
    chest_site.name = "chest_imu"
    # 前胸偏置（在 base_link 零位系中约前移 0.08 m、上移 0.20 m）
    chest_site.pos = R_lp0.T @ np.array([0.08, 0.0, 0.20], dtype=np.float64)
    chest_site.quat = site_quat
    chest_site.size = np.array([0.01, 0.01, 0.01])

    s_acc = spec.add_sensor()
    s_acc.name = "chest_accel"
    s_acc.type = mujoco.mjtSensor.mjSENS_ACCELEROMETER
    s_acc.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_acc.objname = "chest_imu"

    s_gyro = spec.add_sensor()
    s_gyro.name = "chest_gyro"
    s_gyro.type = mujoco.mjtSensor.mjSENS_GYRO
    s_gyro.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_gyro.objname = "chest_imu"

    s_quat = spec.add_sensor()
    s_quat.name = "chest_quat"
    s_quat.type = mujoco.mjtSensor.mjSENS_FRAMEQUAT
    s_quat.objtype = mujoco.mjtObj.mjOBJ_SITE
    s_quat.objname = "chest_imu"

    # 挂载 29 个纯力矩电机（外部 1 kHz PD + 软墙与真机完全一致）
    specs = ACTUATOR_SPECS_BY_PROFILE["identified"]
    hinge_names: list[str] = []
    armatures: list[float] = []
    frictions: list[float | None] = []
    viscous_list: list[float | None] = []
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        jname = joint.name
        _, _, _, effort, armature, frictionloss, viscous_damping = match_spec(jname, specs)
        act = spec.add_actuator()
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.target = jname
        act.name = f"torque_{jname}"
        act.gear = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        act.forcelimited = True
        act.forcerange = np.array([-effort, effort])

        hinge_names.append(jname)
        armatures.append(armature)
        frictions.append(frictionloss)
        viscous_list.append(viscous_damping)

    model = spec.compile()
    for jname, armature, frictionloss, viscous_damping in zip(
        hinge_names, armatures, frictions, viscous_list
    ):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        dof = model.jnt_dofadr[jid]
        model.dof_armature[dof] = armature
        if frictionloss is not None:
            model.dof_frictionloss[dof] = frictionloss
        if viscous_damping is not None:
            model.dof_damping[dof] = viscous_damping

    return model, hinge_names


@dataclass
class ScenarioConfig:
    name: str
    title: str
    use_gravity_filter: bool
    ankle_guard_enabled: bool
    use_tight_ankle_limits: bool
    forward_speed: float
    auto_return_stand: bool
    dcu_roll_bias_deg: float = -4.0
    dcu_bias_decay_deg_s: float = 0.15
    imu_pitch_bias_deg: float = 0.0
    pre_stand_s: float = 1.5
    wait_s: float = 5.0
    forward_s: float = 5.0
    settle_s: float = 8.0
    post_hold_s: float = 2.5
    seed: int = 42
    policy_delay_ms: int = 0  # 仅用于仿真敏感性测试，推理完成前保持上一次目标
    accel_seconds: float | None = None  # RT 起步加速时长 [s]；None 时自动读取 rl_x1.yaml 的 rt_walk_conf.accel_seconds


def load_pd_stand_profile(rl_cfg: dict, joint_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取 rl_x1.yaml 中 pd_zero + pd_stand 叠加后的真实真机 stand 姿态与 PD 增益。"""
    q_des = np.zeros(len(joint_names), dtype=np.float64)
    kp = np.zeros(len(joint_names), dtype=np.float64)
    kd = np.zeros(len(joint_names), dtype=np.float64)
    idx_map = {n: i for i, n in enumerate(joint_names)}
    for ctrl_name in ("pd_zero", "pd_stand"):
        c = rl_cfg["controllers"][ctrl_name]
        for jn, qv, kpv, kdv in zip(c["joint_list"], c["init_state"], c["stiffness"], c["damping"]):
            i = idx_map[jn]
            q_des[i] = float(qv)
            kp[i] = float(kpv)
            kd[i] = float(kdv)
    return q_des, kp, kd


_BANNER_FONT_CACHE = None


def _get_banner_font(size: int = 17):
    """加载清晰粗体中文字体用于视频顶部腾空提示横幅（Windows 优先微软雅黑粗体）。"""
    global _BANNER_FONT_CACHE
    if _BANNER_FONT_CACHE is not None:
        return _BANNER_FONT_CACHE
    for cand in (
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            try:
                _BANNER_FONT_CACHE = ImageFont.truetype(cand, size=size)
                return _BANNER_FONT_CACHE
            except Exception:
                pass
    _BANNER_FONT_CACHE = ImageFont.load_default()
    return _BANNER_FONT_CACHE


def draw_flight_banner(
    frame: np.ndarray,
    contact_mask: int,
    left_z_mm: float,
    right_z_mm: float,
    air_run_ms: int = 0,
) -> np.ndarray:
    """在视频正上方绘制醒目的实时双脚腾空提示横幅（y=0..32px）。"""
    font = _get_banner_font(17)
    h, w = frame.shape[:2]
    bar_h = 32
    img = Image.fromarray(frame)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    min_z = min(left_z_mm, right_z_mm)
    if contact_mask == 0:
        bg = (16, 175, 85, 235)
        border = (140, 255, 180, 255)
        fg = (255, 255, 255, 255)
        text = f"★ 双脚腾空 AIRBORNE ★  离地 {min_z:4.1f}mm  (L:{left_z_mm:4.1f}  R:{right_z_mm:4.1f}mm)  {air_run_ms:3d}ms"
    else:
        bg = (16, 20, 28, 175)
        border = (70, 90, 115, 210)
        fg = (210, 220, 232, 240)
        tag = {1: "左脚支撑 LEFT", 2: "右脚支撑 RIGHT", 3: "双脚着地 DOUBLE"}.get(contact_mask, "STANCE")
        text = f"{tag}   L:{left_z_mm:4.1f}mm   R:{right_z_mm:4.1f}mm"
    draw.rectangle([0, 0, w, bar_h], fill=bg)
    draw.rectangle([0, bar_h - 2, w, bar_h], fill=border)
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    tx = max(8, (w - tw) // 2)
    ty = max(2, (bar_h - 2 - th) // 2 - 1)
    draw.text((tx, ty), text, fill=fg, font=font)
    return np.asarray(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"), dtype=np.uint8)


def draw_hud(frame: np.ndarray, lines: list[str], accent_rgb: tuple[int, int, int], top_y: int = 38) -> np.ndarray:
    """在视频左上角绘制清晰半透明 HUD 面板（默认位于顶部腾空横幅下方）。"""
    font = ImageFont.load_default()
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    metas = []
    for line in lines:
        box = probe.textbbox((0, 0), line, font=font)
        metas.append((line, box[2] - box[0], box[3] - box[1]))
    pad_x, pad_y = 10, 6
    width = max(m[1] for m in metas) + pad_x * 2 + 6
    height = sum(m[2] + 6 for m in metas) + pad_y * 2
    img = Image.fromarray(frame)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([8, top_y, 8 + width, top_y + height], fill=(12, 16, 24, 195))
    draw.rectangle([8, top_y, 13, top_y + height], fill=(*accent_rgb, 255))
    y = top_y + pad_y
    for idx, (line, _, hh) in enumerate(metas):
        color = (*accent_rgb, 255) if idx == 0 else (240, 245, 250, 255)
        draw.text((18, y), line, fill=color, font=font)
        y += hh + 6
    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)


def run_rt_scenario(
    cfg: ScenarioConfig,
    *,
    render: bool = True,
    width: int = 640,
    height: int = 480,
    fps: int = 50,
    csv_path: Path | None = None,
    torque_trace: list | None = None,
    jog_bundle: Path | None = None,
    jog_trace: list | None = None,
    jog_motion: list | None = None,
    jog_cycles: int = 1,
    configure_model: Callable[[mujoco.MjModel, list[str]], None] | None = None,
) -> tuple[dict, list[np.ndarray]]:
    """执行单次按下 RT 键全流程 1 kHz 闭环仿真。"""
    model, joint_names = build_f1_torque_model(DEFAULT_XML, timestep=0.001)
    if configure_model is not None:
        configure_model(model, joint_names)
    data = mujoco.MjData(model)
    foot_parts = collect_foot_meshes(model)

    rl_cfg = yaml.safe_load(RL_X1_YAML.read_text(encoding="utf-8"))
    param_path = PARAMS_YAML if jog_bundle is None else jog_bundle / "params.yaml"
    params = yaml.safe_load(param_path.read_text(encoding="utf-8"))
    assert [j["name"] for j in params["joints"]] == joint_names, "关节顺序与 params.yaml 不一致"

    q0 = np.array([j["q0"] for j in params["joints"]], dtype=np.float64)
    action_scale = np.array([j["action_scale"] for j in params["joints"]], dtype=np.float64)
    kp_s29 = np.array([j["kp"] for j in params["joints"]], dtype=np.float64)
    kd_s29 = np.array([j["kd"] for j in params["joints"]], dtype=np.float64)
    effort_lim = np.array([j["effort_limit"] for j in params["joints"]], dtype=np.float64)
    lower = np.array([j["min_position"] for j in params["joints"]], dtype=np.float64)
    upper = np.array([j["max_position"] for j in params["joints"]], dtype=np.float64)

    # 若模拟优化前基线，则恢复旧版 ±30° 脚踝限位
    la_p, la_r = joint_names.index("left_ankle_pitch_joint"), joint_names.index("left_ankle_roll_joint")
    ra_p, ra_r = joint_names.index("right_ankle_pitch_joint"), joint_names.index("right_ankle_roll_joint")
    if not cfg.use_tight_ankle_limits:
        for idx in (la_p, la_r, ra_p, ra_r):
            lower[idx], upper[idx] = -0.523599, 0.523599

    # 读取 rl_x1.yaml 中腰部解耦保护参数与 RT 起步加速时长，与 C++ 逐位一致
    lguard_cfg = rl_cfg["controllers"]["super_29"].get("lumbar_guard_conf", {})
    l_roll_lim = lguard_cfg.get("roll_limit", [-0.31, 0.295])
    l_pitch_lim = lguard_cfg.get("pitch_limit", [-0.22, 0.75])
    l_debounce_ticks = max(1, int(round(float(lguard_cfg.get("debounce_ms", 50.0)))))
    l_return_vel = float(lguard_cfg.get("return_vel_rad_s", 0.10))
    rt_accel_s = (
        float(cfg.accel_seconds)
        if cfg.accel_seconds is not None
        else float(rl_cfg.get("rt_walk_conf", {}).get("accel_seconds", 0.0))
    )

    lumbar_idx = [
        joint_names.index("lumbar_yaw_joint"),
        joint_names.index("lumbar_roll_joint"),
        joint_names.index("lumbar_pitch_joint"),
    ]
    stand_q, stand_kp, stand_kd = load_pd_stand_profile(rl_cfg, joint_names)

    # 加载 ONNX 推理会话
    ort_opts = ort.SessionOptions()
    ort_opts.intra_op_num_threads = 1
    ort_opts.inter_op_num_threads = 1
    if jog_bundle is None:
        policy_path = POLICY_ONNX
    else:
        name = params.get("policy_file")
        if name and (jog_bundle / name).is_file():
            policy_path = jog_bundle / name
        elif (jog_bundle / "jog_61.onnx").is_file():
            policy_path = jog_bundle / "jog_61.onnx"
        elif (jog_bundle / "jog_60.onnx").is_file():
            policy_path = jog_bundle / "jog_60.onnx"
        else:
            candidates = sorted(jog_bundle.glob("jog_*.onnx"))
            if not candidates:
                raise FileNotFoundError(f"No jog ONNX policy under {jog_bundle}")
            policy_path = candidates[0]
    session = ort.InferenceSession(str(policy_path), ort_opts, providers=["CPUExecutionProvider"])
    if jog_bundle is not None:
        if session.get_inputs()[0].shape[-1] != 469 or cfg.forward_speed != 0:
            raise ValueError("6.x in-place jog requires 469 inputs and zero forward speed")
    if jog_trace is not None or render:
        floor_id = model.geom("floor").id
        foot_bits = {model.geom(f"{side}_ankle_{joint}_link_collision_0").id: bit
                     for side,bit in (("left",1),("right",2)) for joint in ("roll","pitch")}

    # 校验零位时胸部 IMU 与 base_link 严格对齐
    place_on_floor(model, data, foot_parts, stand_q, z_guess=0.60)
    mujoco.mj_forward(model, data)

    # 提取左右脚底（ankle_roll_link）的底面顶点及脚尖/脚跟局部坐标，用于 4 项步态硬门禁统计
    def _extract_sole_geometry(side_prefix: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        for gid, verts in foot_parts:
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if gname == f"{side_prefix}_ankle_roll_link_collision_0":
                R0 = data.geom_xmat[gid].reshape(3, 3)
                p0 = data.geom_xpos[gid]
                w0 = verts @ R0.T + p0
                sole_mask = w0[:, 2] < float(w0[:, 2].min()) + 0.005
                sole_local = verts[sole_mask]
                sole_world = w0[sole_mask]
                toe_local = sole_local[int(np.argmax(sole_world[:, 0]))].copy()
                heel_local = sole_local[int(np.argmin(sole_world[:, 0]))].copy()
                return gid, sole_local.copy(), toe_local, heel_local
        raise RuntimeError(f"未找到 {side_prefix}_ankle_roll_link_collision_0 足底几何")

    left_sole_geom = _extract_sole_geometry("left")
    right_sole_geom = _extract_sole_geometry("right")
    l_ankle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_ankle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    l_knee_idx = joint_names.index("left_knee_pitch_joint")
    r_knee_idx = joint_names.index("right_knee_pitch_joint")

    def _foot_clearance_and_pitch_mm(
        sole_geom: tuple[int, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[float, float]:
        """返回 (脚底最低点离地高度 mm, 脚尖相对脚跟高度差 z_toe - z_heel mm)。"""
        gid, sole_local, toe_local, heel_local = sole_geom
        R = data.geom_xmat[gid].reshape(3, 3)
        p = data.geom_xpos[gid]
        # 只计算 z 分量：w_z = local @ R[2, :] + p[2]
        rz_vec = R[2, :]
        pz = float(p[2])
        min_z_mm = float((sole_local @ rz_vec).min() + pz) * 1000.0
        toe_minus_heel_mm = float((toe_local - heel_local) @ rz_vec) * 1000.0
        return min_z_mm, toe_minus_heel_mm

    # 传感器索引
    acc_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_accel")])
    gyro_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_gyro")])
    quat_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_quat")])

    # 控制器内部状态
    gravity_filter = Super29GravityFilterPy(kp=1.0, accel_sigma=0.8, gravity_norm=9.81)
    ankle_guard = Super29AnkleGuardPy(enabled=cfg.ankle_guard_enabled, wall_kp=300.0, wall_kd=12.0)
    ankle_hw = AnkleHardwareMonitor(ANKLE_YAML)
    rng = np.random.default_rng(cfg.seed)

    # 观测历史环（5 帧，每帧 93 维：[g(3), w(3), q-q0(29), dq(29), action(29)]）
    hist_ring: np.ndarray | None = None
    last_action = np.zeros(29, dtype=np.float32)
    target_s29 = q0.copy()
    if not 0 <= cfg.policy_delay_ms < 20:
        raise ValueError("policy_delay_ms must be within one 20 ms inference period")
    pending_target = None
    cmd_slewed = np.zeros(3, dtype=np.float64)
    cmd_slew_rate = np.array([0.50, 0.30, 0.50], dtype=np.float64)

    # 模式状态机：pd_stand -> (RT) -> super_29(Waiting -> Forward -> Settling -> Hold/StandReturn)
    if jog_cycles < 1 or (jog_cycles > 1 and jog_bundle is None):
        raise ValueError("Repeated commands require a jogging policy")
    total_s = cfg.pre_stand_s + cfg.wait_s + jog_cycles * (cfg.forward_s + cfg.settle_s) + cfg.post_hold_s
    cycles_left = jog_cycles
    total_ticks = int(round(total_s * 1000))
    rt_press_tick = int(round(cfg.pre_stand_s * 1000))
    handover_steps = 200  # 0.2 s @ 1 kHz
    mode = "pd_stand"
    rt_phase = "PRE_STAND"
    phase_start_tick = 0
    handover_tick = 0
    s29_tick = 0
    s29_started = False
    prev_cmd_q = stand_q.copy()
    prev_cmd_kp = stand_kp.copy()
    prev_cmd_kd = stand_kd.copy()
    prev_cmd_eff = np.zeros(29, dtype=np.float64)

    # 模拟真机 pd_stand 回到 stand 时的平缓插值（PDController 3 s 线性插值或直接保持）
    stand_return_start_q = stand_q.copy()
    stand_return_tick = 0

    fault: str | None = None
    fault_time_s: float | None = None
    lumbar_limit_ticks = 0
    wall_active_ticks = 0

    # 模拟 DCU 固件四元数假横滚偏置（初始 -4.0°，静止期缓慢收敛 0.15 deg/s，步行冲击时保持/漂移）
    roll_bias_deg = cfg.dcu_roll_bias_deg

    # 渲染器初始化
    renderer = None
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = 0
    scene_opt.geomgroup[1] = 1
    scene_opt.geomgroup[2] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.6
    cam.elevation = -14.0
    cam.azimuth = 135.0
    track_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if render:
        renderer = mujoco.Renderer(model, height=height, width=width)

    frames: list[np.ndarray] = []
    csv_rows: list[dict] = []

    max_tilt_deg = 0.0
    min_z_m = 9.0
    worst_ankle_arg = 0.0
    min_ankle_margin = 9.0
    forward_vx_samples: list[float] = []
    settle_vx_samples: list[float] = []
    # 4 项步态硬门禁在线采样缓存
    forward_entry_tick: int | None = None
    forward_start_knees: tuple[float, float] = (0.0, 0.0)
    first_step_tick: int | None = None
    first_step_samples: list[tuple[float, float, float, float, float]] = []
    walk_sole_clearance_mm_samples: list[float] = []
    walk_ankle_rel_clearance_mm_samples: list[float] = []
    settle_post3s_tilt_samples: list[float] = []
    settle_post3s_lumb_roll_samples: list[float] = []
    settle_post3s_speed_samples: list[float] = []
    R_imu_pitch_bias = rot_y(math.radians(cfg.imu_pitch_bias_deg))
    entry_filter_roll = 0.0
    entry_quat_roll = 0.0
    entry_logged = False
    fell = False
    fall_time_s: float | None = None
    cur_contact_mask = 3
    cur_air_run_ms = 0

    def pack_obs(ring: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        """与 Super29Observation::Pack 一致：按观测项分组（oldest -> newest），末尾接 3 维速度指令。"""
        terms = np.split(ring, [3, 6, 35, 64], axis=1)
        flat = np.concatenate([t.ravel() for t in terms] + [cmd.astype(np.float32)])
        return flat[None, :]

    render_every = max(1, int(round(1000 / fps)))

    for tick in range(total_ticks):
        t_s = tick * 0.001
        q = data.qpos[7:36].copy()
        dq = data.qvel[6:35].copy()

        # 1. 读取前胸 IMU 真值 + 噪声，并模拟 DCU 固件四元数偏置
        gyro_true = data.sensordata[gyro_adr : gyro_adr + 3].copy()
        accel_true = data.sensordata[acc_adr : acc_adr + 3].copy()
        quat_true = data.sensordata[quat_adr : quat_adr + 4].copy()

        gyro_meas = gyro_true + rng.normal(0.0, 0.004, size=3)
        accel_meas = accel_true + rng.normal(0.0, 0.06, size=3)
        if cfg.imu_pitch_bias_deg != 0.0:
            # 模拟前胸 IMU 安装静态俯仰零偏（正 pitch_bias 对应观测俯仰偏正）
            accel_meas = R_imu_pitch_bias.T @ accel_meas

        # 上位机门控重力估计器在所有状态下持续运行（含 pd_stand）
        g_torso_filter = gravity_filter.update(gyro_meas, accel_meas, 0.001)

        # 构造带假横滚偏置的 DCU 固件四元数重力投影（与真机 Run 2~4 一致）
        if abs(float(np.linalg.norm(accel_true)) - 9.81) < 0.8:
            # 静止阶段以 ~0.15 deg/s 缓慢向 0 收敛
            step_decay = cfg.dcu_bias_decay_deg_s * 0.001
            if roll_bias_deg < 0.0:
                roll_bias_deg = min(0.0, roll_bias_deg + step_decay)
            elif roll_bias_deg > 0.0:
                roll_bias_deg = max(0.0, roll_bias_deg - step_decay)
        R_torso_true = quat_mat(quat_true)
        R_torso_biased = R_torso_true @ rot_x(math.radians(roll_bias_deg))
        g_torso_quat = R_torso_biased.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        # 2. 检测 RT 键按下事件（t = pre_stand_s）
        if tick == rt_press_tick:
            mode = "super_29"
            rt_phase = "WAITING"
            phase_start_tick = tick
            handover_tick = 0
            s29_tick = 0
            s29_started = False
            hist_ring = None
            last_action.fill(0.0)
            cmd_slewed.fill(0.0)
            lumbar_limit_ticks = 0
            # 记录交接起点指令
            prev_cmd_q = stand_q.copy()
            prev_cmd_kp = stand_kp.copy()
            prev_cmd_kd = stand_kd.copy()
            prev_cmd_eff = np.zeros(29, dtype=np.float64)

        # 3. 更新 RT 定时状态机
        rt_cmd_vx: float | None = None
        if mode == "super_29" and fault is None:
            phase_elapsed = (tick - phase_start_tick) * 0.001
            policy_ready = s29_started and handover_tick >= handover_steps
            if rt_phase == "WAITING":
                rt_cmd_vx = 0.0
                if phase_elapsed >= cfg.wait_s:
                    rt_phase = "FORWARD" if policy_ready else "SETTLING"
                    phase_start_tick = tick
                    if rt_phase == "FORWARD" and forward_entry_tick is None:
                        forward_entry_tick = tick
                        forward_start_knees = (float(q[l_knee_idx]), float(q[r_knee_idx]))
            elif rt_phase == "FORWARD":
                rt_cmd_vx = cfg.forward_speed
                if (not policy_ready) or phase_elapsed >= cfg.forward_s:
                    rt_phase = "SETTLING"
                    phase_start_tick = tick
            elif rt_phase == "SETTLING":
                rt_cmd_vx = 0.0
                if policy_ready and phase_elapsed >= cfg.settle_s:
                    if cycles_left > 1:
                        cycles_left -= 1
                        rt_phase = "FORWARD"
                        phase_start_tick = tick
                    elif cfg.auto_return_stand:
                        mode = "stand_return"
                        rt_phase = "AUTO_STAND_RETURN"
                        stand_return_start_q = q.copy()
                        stand_return_tick = 0
                    else:
                        rt_phase = "HOLD_SUPER29"
            elif rt_phase == "HOLD_SUPER29":
                rt_cmd_vx = 0.0

        # 4. 计算当前控制力矩
        wall_active_now = False
        if mode == "pd_stand":
            tau = stand_kp * (stand_q - q) - stand_kd * dq
        elif mode == "stand_return":
            # 模拟真机 PDController 切回 stand 时 1 s 线性插值到 pd_stand 姿态
            alpha = min(1.0, stand_return_tick / 1000.0)
            stand_return_tick += 1
            q_ref = (1.0 - alpha) * stand_return_start_q + alpha * stand_q
            tau = stand_kp * (q_ref - q) - stand_kd * dq
        else:
            # super_29 模式
            g_torso = g_torso_filter if cfg.use_gravity_filter else g_torso_quat
            if not entry_logged:
                entry_logged = True
                _, entry_filter_roll = gravity_to_pitch_roll_deg(g_torso_filter)
                _, entry_quat_roll = gravity_to_pitch_roll_deg(g_torso_quat)

            # 精确复现 super29_controller.cc 的 torso -> pelvis 运动学反算
            qy, qr, qp = q[lumbar_idx[0]], q[lumbar_idx[1]], q[lumbar_idx[2]]
            dqy, dqr, dqp = dq[lumbar_idx[0]], dq[lumbar_idx[1]], dq[lumbar_idx[2]]
            R_yaw = rot_z(qy)
            R_yr = R_yaw @ rot_x(-qr)
            R_t2p = R_yr @ rot_y(qp)
            w_rel = (
                np.array([0.0, 0.0, dqy])
                + R_yaw @ np.array([-dqr, 0.0, 0.0])
                + R_yr @ np.array([0.0, dqp, 0.0])
            )
            g_pelvis = R_t2p @ g_torso
            w_pelvis = R_t2p @ gyro_meas - w_rel

            # 检查硬件安全保护（解耦腰部越限防抖 + 回拉不累加、倾角超限、并联脚踝 FK 越表/奇异）
            if fault is None:
                lr_q, lr_dq = q[lumbar_idx[1]], dq[lumbar_idx[1]]
                lp_q, lp_dq = q[lumbar_idx[2]], dq[lumbar_idx[2]]
                lr_breach = (lr_q <= l_roll_lim[0] and lr_dq < l_return_vel) or (
                    lr_q >= l_roll_lim[1] and lr_dq > -l_return_vel
                )
                lp_breach = (lp_q <= l_pitch_lim[0] and lp_dq < l_return_vel) or (
                    lp_q >= l_pitch_lim[1] and lp_dq > -l_return_vel
                )
                lumbar_limit_ticks = lumbar_limit_ticks + 1 if (lr_breach or lp_breach) else 0

                if lumbar_limit_ticks >= l_debounce_ticks:
                    fault = "ZERO_EFFORT(lumbar_limit)"
                    fault_time_s = t_s
                elif -g_pelvis[2] < math.cos(0.60):
                    fault = "PASSIVE_DAMPING(tilt>34.4deg)"
                    fault_time_s = t_s

            # 50 Hz 策略推理
            if fault is None and s29_tick == 0:
                req = np.zeros(3, dtype=np.float64)
                if handover_tick >= handover_steps and rt_cmd_vx is not None:
                    req[0] = rt_cmd_vx
                req = np.clip(req, [-0.70, -0.40, -1.00], [max(1.10, cfg.forward_speed), 0.40, 1.00])
                max_step = cmd_slew_rate / 50.0
                # RT 起步加速阶段按 accel_seconds [0.0, 2.0] s 从 0 线性加速（0 s 为瞬时阶跃），
                # 减速回零阶段仍按 command_conf.slew_per_second 平滑刹车，与 C++ super29_controller.cc 严格一致
                is_rt_accel = abs(req[0]) > abs(cmd_slewed[0]) and (
                    cmd_slewed[0] == 0.0 or req[0] * cmd_slewed[0] >= 0.0
                )
                if is_rt_accel:
                    if rt_accel_s <= 0.0:
                        cmd_slewed[0] = req[0]
                    else:
                        accel_step = abs(req[0]) / (rt_accel_s * 50.0)
                        cmd_slewed[0] += float(np.clip(req[0] - cmd_slewed[0], -accel_step, accel_step))
                else:
                    cmd_slewed[0] += float(np.clip(req[0] - cmd_slewed[0], -max_step[0], max_step[0]))
                cmd_slewed[1:] += np.clip(req[1:] - cmd_slewed[1:], -max_step[1:], max_step[1:])

                frame_obs = np.concatenate(
                    [g_pelvis, w_pelvis, q - q0, dq, last_action.astype(np.float64)]
                ).astype(np.float32)
                if hist_ring is None:
                    hist_ring = np.repeat(frame_obs[None, :], 5, axis=0)
                else:
                    hist_ring = np.concatenate([hist_ring[1:], frame_obs[None, :]], axis=0)

                goal = cmd_slewed if jog_bundle is None else np.r_[cmd_slewed, float(rt_phase == "FORWARD")]
                obs_in = pack_obs(hist_ring, goal)
                action_out = session.run(["actions"], {"obs": obs_in})[0][0]
                last_action = action_out.astype(np.float32, copy=True)
                raw_tgt = q0 + action_scale * action_out.astype(np.float64)
                tgt = np.clip(raw_tgt, lower, upper)
                # 施加并联脚踝耦合目标包络限幅
                tgt[la_p], tgt[la_r] = ankle_guard.clamp_target(tgt[la_p], tgt[la_r])
                tgt[ra_p], tgt[ra_r] = ankle_guard.clamp_target(tgt[ra_p], tgt[ra_r])
                pending_target = tgt
            if fault is None and pending_target is not None and s29_tick == cfg.policy_delay_ms:
                target_s29 = pending_target
                pending_target = None
                s29_started = True
            s29_tick = (s29_tick + 1) % 20

            # 1 kHz 力矩合成 + 软墙 + 200 ms 交接
            if fault is not None:
                if fault.startswith("ZERO_EFFORT"):
                    tau = np.zeros(29, dtype=np.float64)
                else:
                    tau = -kd_s29 * dq
            elif not s29_started:
                tau = prev_cmd_kp * (prev_cmd_q - q) - prev_cmd_kd * dq + prev_cmd_eff
            else:
                blend = 1.0
                if handover_tick < handover_steps:
                    handover_tick += 1
                    blend = handover_tick / float(handover_steps)

                extra_tau = np.zeros(29, dtype=np.float64)
                if ankle_guard.enabled:
                    lp_t, lr_t = ankle_guard.soft_wall_torque(q[la_p], dq[la_p], q[la_r], dq[la_r])
                    rp_t, rr_t = ankle_guard.soft_wall_torque(q[ra_p], dq[ra_p], q[ra_r], dq[ra_r])
                    extra_tau[la_p] += lp_t
                    extra_tau[la_r] += lr_t
                    extra_tau[ra_p] += rp_t
                    extra_tau[ra_r] += rr_t
                    if abs(lp_t) + abs(lr_t) + abs(rp_t) + abs(rr_t) > 1e-6:
                        wall_active_now = True
                        wall_active_ticks += 1

                # 对非脚踝关节做位置 PD 混合，对脚踝做力矩混合（与 GetJointCmdData 一致）
                tau = np.zeros(29, dtype=np.float64)
                ankle_set = {la_p, la_r, ra_p, ra_r}
                for i in range(29):
                    if i in ankle_set:
                        t_new = np.clip(
                            kp_s29[i] * (target_s29[i] - q[i]) - kd_s29[i] * dq[i] + extra_tau[i],
                            -effort_lim[i],
                            effort_lim[i],
                        )
                        t_prev = prev_cmd_kp[i] * (prev_cmd_q[i] - q[i]) - prev_cmd_kd[i] * dq[i]
                        tau[i] = (1.0 - blend) * t_prev + blend * t_new
                    else:
                        q_cmd = (1.0 - blend) * prev_cmd_q[i] + blend * target_s29[i]
                        kp_cmd = (1.0 - blend) * prev_cmd_kp[i] + blend * kp_s29[i]
                        kd_cmd = (1.0 - blend) * prev_cmd_kd[i] + blend * kd_s29[i]
                        tau[i] = kp_cmd * (q_cmd - q[i]) - kd_cmd * dq[i]

        # 5. 并联脚踝硬件 FK 查表/奇异监测（若超表或奇异，模拟 DCU 抛出异常并全身卸力）
        l_arg, l_margin = ankle_hw.eval_ankle(q[la_p], q[la_r], is_left=True)
        r_arg, r_margin = ankle_hw.eval_ankle(q[ra_p], q[ra_r], is_left=False)
        cur_arg = max(l_arg, r_arg)
        cur_margin = min(l_margin, r_margin)
        if tick >= rt_press_tick:
            worst_ankle_arg = max(worst_ankle_arg, cur_arg)
            min_ankle_margin = min(min_ankle_margin, cur_margin)
            if fault is None and (cur_arg >= 0.999 or cur_margin < 0.0):
                fault = "ZERO_EFFORT(ankle_fk_oob)"
                fault_time_s = t_s
                tau = np.zeros(29, dtype=np.float64)

        data.ctrl[:] = np.clip(tau, -effort_lim, effort_lim)
        mujoco.mj_step(model, data)

        # 6. 采集真值指标（骨盆速度、高度、真实躯干倾角）
        R_pelvis = quat_mat(data.qpos[3:7])
        v_pelvis = R_pelvis.T @ data.qvel[0:3]
        act_vx, act_vy = float(v_pelvis[0]), float(v_pelvis[1])
        act_wz = float(data.qvel[5])
        rz = float(data.qpos[2])
        gz_true = max(-1.0, min(1.0, float(R_pelvis[2, 2])))
        tilt_deg = math.degrees(math.acos(gz_true))

        if jog_trace is not None or render:
            cur_contact_mask = 0
            for c in data.contact:
                if c.dist <= 0 and floor_id in c.geom:
                    cur_contact_mask |= foot_bits.get(int(c.geom[0]+c.geom[1]-floor_id), 0)
            cur_air_run_ms = (cur_air_run_ms + 1) if cur_contact_mask == 0 else 0

        if tick >= rt_press_tick:
            if jog_motion is not None and (tick-rt_press_tick) % 40 == 0:
                jog_motion.append(data.qpos.copy())
            if jog_trace is not None:
                jog_trace.append((tick-rt_press_tick, rt_phase, cur_contact_mask, *data.qpos[:2],
                                  tilt_deg, float(np.abs(data.qfrc_actuator[6:35]).max())))
            if torque_trace is not None:
                # tau 为最终限幅前需求（脚踝已做局部限幅），qfrc_actuator 为实际关节广义力。
                torque_trace.append((tick - rt_press_tick, rt_phase, float(cmd_slewed[0]),
                                     tilt_deg, tau.copy(), data.qfrc_actuator[6:35].copy()))
            max_tilt_deg = max(max_tilt_deg, tilt_deg)
            min_z_m = min(min_z_m, rz)
            if not fell and (tilt_deg > 55.0 or rz < 0.35):
                fell = True
                fall_time_s = t_s
            if rt_phase == "FORWARD" and (tick - phase_start_tick) >= 1500:
                forward_vx_samples.append(act_vx)
            if rt_phase == "SETTLING" and (tick - phase_start_tick) >= 3000:
                settle_vx_samples.append(act_vx)
            if (rt_phase == "SETTLING" and (tick - phase_start_tick) >= 3000) or rt_phase == "HOLD_SUPER29":
                if tick % 20 == 0:
                    settle_post3s_tilt_samples.append(tilt_deg)
                    settle_post3s_lumb_roll_samples.append(abs(float(q[lumbar_idx[1]])))
                    settle_post3s_speed_samples.append(math.hypot(act_vx, act_vy))

            # 步态净空与首步起膝/防拖尖采样（50 Hz，与真机诊断同频）
            if tick % 20 == 0 and forward_entry_tick is not None:
                l_clr_mm, l_tmh_mm = _foot_clearance_and_pitch_mm(left_sole_geom)
                r_clr_mm, r_tmh_mm = _foot_clearance_and_pitch_mm(right_sole_geom)
                if rt_phase == "FORWARD":
                    dt_fwd_ms = tick - forward_entry_tick
                    if first_step_tick is None:
                        lk_inc = float(q[l_knee_idx]) - forward_start_knees[0]
                        rk_inc = float(q[r_knee_idx]) - forward_start_knees[1]
                        if lk_inc >= 0.12 or rk_inc >= 0.12 or max(l_clr_mm, r_clr_mm) >= 10.0:
                            first_step_tick = tick
                    if first_step_tick is not None and (tick - first_step_tick) <= 450:
                        first_step_samples.append(
                            ((tick - first_step_tick) * 0.001, l_clr_mm, l_tmh_mm, r_clr_mm, r_tmh_mm)
                        )
                    if dt_fwd_ms >= 1000:
                        walk_sole_clearance_mm_samples.append(max(l_clr_mm, r_clr_mm))
                        ankle_rel_mm = (
                            abs(float(data.xpos[l_ankle_body_id, 2] - data.xpos[r_ankle_body_id, 2]))
                            * 1000.0
                        )
                        walk_ankle_rel_clearance_mm_samples.append(ankle_rel_mm)

        if tick % 20 == 0:
            fp_deg, fr_deg = gravity_to_pitch_roll_deg(g_torso_filter)
            qp_deg, qr_deg = gravity_to_pitch_roll_deg(g_torso_quat)
            g_pelv_true = R_pelvis.T @ np.array([0.0, 0.0, -1.0])
            pelv_p_true_deg, _ = gravity_to_pitch_roll_deg(g_pelv_true)
            lumb_p_deg = math.degrees(float(q[lumbar_idx[2]]))
            csv_rows.append(
                {
                    "t_s": round(t_s, 3),
                    "t_since_rt_s": round(t_s - cfg.pre_stand_s, 3),
                    "mode": mode,
                    "phase": rt_phase,
                    "cmd_vx": round(float(cmd_slewed[0]) if mode == "super_29" else 0.0, 4),
                    "act_vx": round(act_vx, 4),
                    "act_vy": round(act_vy, 4),
                    "act_wz": round(act_wz, 4),
                    "pelvis_z": round(rz, 4),
                    "true_tilt_deg": round(tilt_deg, 3),
                    "pelvis_pitch_deg": round(pelv_p_true_deg, 3),
                    "lumbar_pitch_deg": round(lumb_p_deg, 3),
                    "filter_roll_deg": round(fr_deg, 3),
                    "biased_quat_roll_deg": round(qr_deg, 3),
                    "filter_pitch_deg": round(fp_deg, 3),
                    "l_ap": round(float(q[la_p]), 4),
                    "l_ar": round(float(q[la_r]), 4),
                    "r_ap": round(float(q[ra_p]), 4),
                    "r_ar": round(float(q[ra_r]), 4),
                    "ankle_max_arg": round(cur_arg, 4),
                    "ankle_min_margin_rad": round(cur_margin, 4),
                    "wall_active": int(wall_active_now),
                    "fault": fault or "",
                }
            )

        if render and renderer is not None and (tick % render_every == 0):
            cam.lookat[:] = data.xpos[track_body_id]
            cam.lookat[2] = max(0.55, float(data.xpos[track_body_id, 2]))
            renderer.update_scene(data, camera=cam, scene_option=scene_opt)
            img = renderer.render().copy()
            _, fr_deg = gravity_to_pitch_roll_deg(g_torso_filter)
            _, qr_deg = gravity_to_pitch_roll_deg(g_torso_quat)
            g_pelv_true = R_pelvis.T @ np.array([0.0, 0.0, -1.0])
            pelv_p_true_deg, _ = gravity_to_pitch_roll_deg(g_pelv_true)
            lumb_p_deg = math.degrees(float(q[lumbar_idx[2]]))
            t_rt = t_s - cfg.pre_stand_s
            rt_tag = f"RT+{t_rt:5.2f}s" if t_rt >= 0.0 else f"RT{t_rt:+5.2f}s"
            status_txt = fault if fault else ("FELL" if fell else "OK")
            accent = (240, 80, 70) if (fault or fell) else (70, 220, 140)
            lines = [
                f"{cfg.title}  [{rt_phase}]",
                f"{rt_tag}  CMD vx={cmd_slewed[0] if mode=='super_29' else 0.0:+.2f}  ACT vx={act_vx:+.2f} m/s  x={data.qpos[0]:+.2f}m",
                f"z={rz:.2f}m  tilt={tilt_deg:4.1f}deg  roll(flt={fr_deg:+.1f} / quat={qr_deg:+.1f}deg)",
                f"ankle |arg|={cur_arg:.3f}  FK_margin={cur_margin:+.3f}rad  wall={'ON' if wall_active_now else 'off'}  [{status_txt}]",
            ]
            l_clr_now, _ = _foot_clearance_and_pitch_mm(left_sole_geom)
            r_clr_now, _ = _foot_clearance_and_pitch_mm(right_sole_geom)
            img = draw_flight_banner(img, cur_contact_mask, l_clr_now, r_clr_now, cur_air_run_ms)
            frames.append(draw_hud(img, lines, accent))

    if renderer is not None:
        renderer.close()

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # 汇总 4 项步态硬门禁指标（对齐 exp_sm_f1_4.3 验收标准）
    first_step_resp_s = (
        round((first_step_tick - forward_entry_tick) * 0.001, 3)
        if (first_step_tick is not None and forward_entry_tick is not None)
        else None
    )
    first_step_swing_side: str | None = None
    first_step_peak_clr_mm = 0.0
    first_step_min_tmh_mm: float | None = None
    if first_step_samples:
        l_peak = max(s[1] for s in first_step_samples)
        r_peak = max(s[3] for s in first_step_samples)
        if l_peak >= r_peak:
            first_step_swing_side = "left"
            first_step_peak_clr_mm = l_peak
            # 取首步前半段起脚阶段（0~0.30s）的最小 toe-heel 差，抓拖尖瞬间
            first_step_min_tmh_mm = min(s[2] for s in first_step_samples if s[0] <= 0.30)
        else:
            first_step_swing_side = "right"
            first_step_peak_clr_mm = r_peak
            first_step_min_tmh_mm = min(s[4] for s in first_step_samples if s[0] <= 0.30)

    walk_sole_clr_p90_mm = (
        round(float(np.percentile(walk_sole_clearance_mm_samples, 90)), 2)
        if walk_sole_clearance_mm_samples
        else 0.0
    )
    walk_ankle_rel_p90_mm = (
        round(float(np.percentile(walk_ankle_rel_clearance_mm_samples, 90)), 2)
        if walk_ankle_rel_clearance_mm_samples
        else 0.0
    )
    settle_post3s_max_tilt = (
        round(float(max(settle_post3s_tilt_samples)), 2) if settle_post3s_tilt_samples else 99.0
    )
    settle_post3s_max_lr = (
        round(float(max(settle_post3s_lumb_roll_samples)), 4)
        if settle_post3s_lumb_roll_samples
        else 9.0
    )
    settle_post3s_mean_spd = (
        round(float(np.mean(settle_post3s_speed_samples)), 4)
        if settle_post3s_speed_samples
        else 9.0
    )

    gate_first_step_resp = first_step_resp_s is not None and first_step_resp_s < 0.50
    gate_no_toe_drag = first_step_min_tmh_mm is not None and first_step_min_tmh_mm >= -10.0
    gate_walk_clearance = walk_ankle_rel_p90_mm >= 22.0
    gate_settle_3s = (
        (not fell)
        and (fault is None)
        and bool(settle_post3s_tilt_samples)
        and settle_post3s_max_tilt <= 6.0
        and settle_post3s_max_lr <= 0.20
        and settle_post3s_mean_spd <= 0.05
    )

    summary = {
        "scenario": cfg.name,
        "forward_speed_cmd": cfg.forward_speed,
        "accel_seconds": rt_accel_s,
        "use_gravity_filter": cfg.use_gravity_filter,
        "ankle_guard_enabled": cfg.ankle_guard_enabled,
        "auto_return_stand": cfg.auto_return_stand,
        "dcu_roll_bias_deg": cfg.dcu_roll_bias_deg,
        "imu_pitch_bias_deg": cfg.imu_pitch_bias_deg,
        "entry_filter_roll_deg": round(entry_filter_roll, 3),
        "entry_biased_quat_roll_deg": round(entry_quat_roll, 3),
        "fell": fell,
        "fall_time_s": round(fall_time_s, 3) if fall_time_s is not None else None,
        "fault": fault,
        "fault_time_s": round(fault_time_s, 3) if fault_time_s is not None else None,
        "max_tilt_deg": round(max_tilt_deg, 2),
        "min_z_m": round(min_z_m, 3),
        "final_x_m": round(float(data.qpos[0]), 3),
        "mean_forward_vx_mps": round(float(np.mean(forward_vx_samples)), 3) if forward_vx_samples else 0.0,
        "mean_settle_vx_mps": round(float(np.mean(settle_vx_samples)), 3) if settle_vx_samples else 0.0,
        "worst_ankle_arg": round(worst_ankle_arg, 4),
        "min_ankle_fk_margin_rad": round(min_ankle_margin, 4),
        "ankle_wall_active_ms": wall_active_ticks,
        "first_step_response_s": first_step_resp_s,
        "first_step_swing_side": first_step_swing_side,
        "first_step_peak_clearance_mm": round(first_step_peak_clr_mm, 2),
        "first_step_min_toe_minus_heel_mm": (
            round(first_step_min_tmh_mm, 2) if first_step_min_tmh_mm is not None else None
        ),
        "walk_ankle_rel_clearance_p90_mm": walk_ankle_rel_p90_mm,
        "walk_sole_min_clearance_p90_mm": walk_sole_clr_p90_mm,
        "settle_post3s_max_tilt_deg": settle_post3s_max_tilt,
        "settle_post3s_max_lumbar_roll_rad": settle_post3s_max_lr,
        "settle_post3s_mean_speed_mps": settle_post3s_mean_spd,
        "gait_gates": {
            "first_step_lt_0p50s": gate_first_step_resp,
            "first_step_no_toe_drag": gate_no_toe_drag,
            "walk_clearance_p90_ge_22mm": gate_walk_clearance,
            "settled_within_3s": gate_settle_3s,
        },
        "gait_gates_pass": bool(
            gate_first_step_resp and gate_no_toe_drag and gate_walk_clearance and gate_settle_3s
        ),
    }
    return summary, frames


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
    ) as writer:
        for fr in frames:
            writer.append_data(fr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "czy/sm_exp/artifacts/exp_sm_f1_4.1r/rt_deploy_sim",
    )
    parser.add_argument("--forward-speed", type=float, default=0.60)
    parser.add_argument("--accel-seconds", type=float, default=None, help="覆盖 rl_x1.yaml 中的 rt_walk_conf.accel_seconds [s]")
    parser.add_argument("--bias-deg", type=float, default=-4.0)
    parser.add_argument("--pitch-bias-deg", type=float, default=0.0, help="注入前胸 IMU 静态俯仰零偏 (deg)")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--model", type=str, default=None, help="覆盖 rl_x1.yaml 中的 active_model（如 4.1r / 4.2）")
    parser.add_argument("--policy", type=Path, default=None, help="直接指定 super_29.onnx 路径（覆盖 --model）")
    parser.add_argument("--params", type=Path, default=None, help="直接指定 params.yaml 路径（覆盖 --model）")
    parser.add_argument("--after-only", action="store_true", help="仅运行优化后真机链路并输出 4 项步态硬门禁")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--sweep-speeds", action="store_true")
    args = parser.parse_args()

    global POLICY_ONNX, PARAMS_YAML
    if args.policy is not None:
        POLICY_ONNX = args.policy.resolve()
        if args.params is not None:
            PARAMS_YAML = args.params.resolve()
        else:
            cand = POLICY_ONNX.parent / "params.yaml"
            if cand.exists():
                PARAMS_YAML = cand
        print(f"[RT-Sim] Custom policy = {POLICY_ONNX} (params = {PARAMS_YAML})", flush=True)
    else:
        chosen_model, POLICY_ONNX, PARAMS_YAML = resolve_super29_policy(
            yaml.safe_load(RL_X1_YAML.read_text(encoding="utf-8")), args.model
        )
        print(f"[RT-Sim] Active super_29 model = {chosen_model} ({POLICY_ONNX.relative_to(DEPLOY_ROOT)})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)

    if args.sweep_speeds:
        for spd in (0.45, 0.50, 0.60):
            s_cfg = ScenarioConfig(
                name=f"opt_{spd:.2f}",
                title=f"AFTER OPT ({spd:.2f} m/s)",
                use_gravity_filter=True,
                ankle_guard_enabled=True,
                use_tight_ankle_limits=True,
                forward_speed=spd,
                auto_return_stand=False,
                dcu_roll_bias_deg=args.bias_deg,
                imu_pitch_bias_deg=args.pitch_bias_deg,
            )
            stats, _ = run_rt_scenario(s_cfg, render=False)
            print(json.dumps(stats, ensure_ascii=False))
        return

    after_cfg = ScenarioConfig(
        name="after_opt",
        title=f"AFTER OPT (Gated Filter + AnkleGuard + Hold {args.forward_speed:.2f}m/s)",
        use_gravity_filter=True,
        ankle_guard_enabled=True,
        use_tight_ankle_limits=True,
        forward_speed=args.forward_speed,
        auto_return_stand=False,
        dcu_roll_bias_deg=args.bias_deg,
        imu_pitch_bias_deg=args.pitch_bias_deg,
        accel_seconds=args.accel_seconds,
    )

    if args.after_only:
        print("[RT-Sim] Running AFTER optimization scenario (gait gate check)...", flush=True)
        after_stats, after_frames = run_rt_scenario(
            after_cfg,
            render=not args.no_video,
            width=640,
            height=480,
            fps=args.fps,
            csv_path=args.out / "rt_walk_after_opt.csv",
        )
        print("AFTER :", json.dumps(after_stats, ensure_ascii=False), flush=True)
        if not args.no_video:
            opt_mp4 = args.out / "rt_walk_after_opt.mp4"
            write_video(opt_mp4, after_frames, args.fps)
            print(f"[RT-Sim] Saved {opt_mp4}", flush=True)
        summary_path = args.out / "rt_walk_summary.json"
        summary_path.write_text(
            json.dumps({"after": after_stats}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[RT-Sim] Saved {summary_path}", flush=True)
        return

    before_cfg = ScenarioConfig(
        name="before_opt",
        title="BEFORE (Biased Quat + No AnkleGuard + Auto Stand)",
        use_gravity_filter=False,
        ankle_guard_enabled=False,
        use_tight_ankle_limits=False,
        forward_speed=0.60,
        auto_return_stand=True,
        dcu_roll_bias_deg=args.bias_deg,
        imu_pitch_bias_deg=args.pitch_bias_deg,
    )

    print("[RT-Sim] Running BEFORE optimization baseline...", flush=True)
    before_stats, before_frames = run_rt_scenario(
        before_cfg,
        render=not args.no_video,
        width=640,
        height=480,
        fps=args.fps,
        csv_path=args.out / "rt_walk_before_opt.csv",
    )
    print("BEFORE:", json.dumps(before_stats, ensure_ascii=False), flush=True)

    print("[RT-Sim] Running AFTER optimization scenario...", flush=True)
    after_stats, after_frames = run_rt_scenario(
        after_cfg,
        render=not args.no_video,
        width=640,
        height=480,
        fps=args.fps,
        csv_path=args.out / "rt_walk_after_opt.csv",
    )
    print("AFTER :", json.dumps(after_stats, ensure_ascii=False), flush=True)

    if not args.no_video:
        opt_mp4 = args.out / "rt_walk_after_opt.mp4"
        cmp_mp4 = args.out / "rt_walk_before_vs_after_comparison.mp4"
        write_video(opt_mp4, after_frames, args.fps)
        # 拼接左右同屏对比视频（中间留 4px 灰线分隔）
        n = min(len(before_frames), len(after_frames))
        sep = np.full((before_frames[0].shape[0], 4, 3), 220, dtype=np.uint8)
        cmp_frames = [np.concatenate([before_frames[i], sep, after_frames[i]], axis=1) for i in range(n)]
        write_video(cmp_mp4, cmp_frames, args.fps)
        print(f"[RT-Sim] Saved {opt_mp4}", flush=True)
        print(f"[RT-Sim] Saved {cmp_mp4}", flush=True)

    summary_path = args.out / "rt_walk_summary.json"
    summary_path.write_text(
        json.dumps({"before": before_stats, "after": after_stats}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[RT-Sim] Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
