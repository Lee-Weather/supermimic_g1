#!/usr/bin/env python3
"""Weichai F1-29 SuperMimic 速度控制策略本地 MuJoCo 闭环回放器（纯 numpy，无需 torch）。

本脚本直接复现 mjlab 训练与部署的观测/动作闭环契约：
    obs  = [cmd(3), rep_state(68)]
           rep_state = [z(1), g_b(3), v_b(3), w_b(3), qj(29), vj(29)]
    ctrl = default_joint_pos + action_scale * action

并在原生 MuJoCo 3.x 引擎中以 50 Hz（dt=0.005 s，4 子步）驱动 Weichai F1-29 实体模型，
用于零成本本地复现三轴速度回放视频、补全云端平台漏传视频，以及与云端 replay_summary.csv
进行跨引擎数值对拍验证。

示例用法：
    python tools/replay_f1_velocity_local.py \\
        --ckpt models/f1_walk_velocity_80k_20261201/actor.pt \\
        --out czy/sm_exp/artifacts/exp_sm_f1_3/replay_velocity \\
        --skip-existing
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import supermimic_ckpt as ckpt_lib  # noqa: E402

DEFAULT_XML = (
    REPO
    / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
)
DEFAULT_CKPT = REPO / "models/f1_walk_velocity_80k_20261201/actor.pt"
DEFAULT_PACKED = REPO / "datasets/walk_pure_v0.1/packed"

# 与 exp_sm_f1_3 云端 TASK_20261202_058 完全一致的 9 段三轴速度测试脚本
DEFAULT_VELOCITY_SCRIPT = (
    "0,0,0:0.4,0,0:0.8,0,0:-0.3,0,0:0,0.2,0:0,-0.2,0:0,0,1.2:0,0,-1.2:0.5,0,0.8"
)

# F1 脚底碰撞网格名称（与 f1_constants.py / check_f1_motion_dataset.py 保持一致）
FOOT_GEOM_RE = re.compile(r"^(left|right)_ankle_(pitch|roll)_link_collision_0$")
FOOT_GEOMS = (
    "left_ankle_pitch_link_collision_0",
    "left_ankle_roll_link_collision_0",
    "right_ankle_pitch_link_collision_0",
    "right_ankle_roll_link_collision_0",
)

# 执行器参数表：(正则匹配, stiffness kp, damping kd, effort_limit, armature, frictionloss, viscous_damping)
# identified：第一层真机辨识参数（同步自 f1_constants.py 与 czy/real/parameter_identification.json）
# legacy：exp_sm_f1_2.1 / exp_sm_f1_3 训练时使用的旧参数（用于复现旧权重）
ACTUATOR_SPECS_BY_PROFILE: dict[str, tuple[tuple[str, float, float, float, float, float | None, float | None], ...]] = {
    "identified": (
        (r".*_hip_pitch_joint$", 70.0, 9.5, 130.0, 0.063828, 1.2195, 0.363),
        (r".*_hip_roll_joint$", 70.0, 9.0, 130.0, 0.063828, 1.2195, 0.363),
        (r".*_hip_yaw_joint$", 90.0, 4.2, 130.0, 0.063828, 0.6205, 0.0825),
        (r".*_knee_pitch_joint$", 90.0, 7.0, 130.0, 0.063828, 0.60, 0.45),
        (r".*_ankle_pitch_joint$", 60.0, 4.3, 241.875, 0.17428608, 0.5427, 0.7368),
        (r".*_ankle_roll_joint$", 45.0, 2.3, 144.0, 0.0648, 0.3716, 0.4803),
        (r"^lumbar_(yaw|roll)_joint$", 120.0, 8.0, 150.0, 0.01, None, None),
        (r"^lumbar_pitch_joint$", 120.0, 8.0, 180.0, 0.01, None, None),
        (r".*_shoulder_(pitch|roll|yaw)_joint$", 35.0, 2.0, 20.0, 0.01, None, None),
        (r".*_elbow_(pitch|yaw)_joint$", 35.0, 2.0, 20.0, 0.01, None, None),
        (r".*_wrist_(pitch|roll)_joint$", 20.0, 1.0, 10.0, 0.01, None, None),
    ),
    "legacy": (
        (r".*_hip_pitch_joint$", 65.0, 8.0, 130.0, 0.063828, None, None),
        (r".*_hip_roll_joint$", 70.0, 8.0, 130.0, 0.063828, None, None),
        (r".*_hip_yaw_joint$", 90.0, 4.2, 130.0, 0.063828, None, None),
        (r".*_knee_pitch_joint$", 90.0, 6.9, 130.0, 0.063828, None, None),
        (r".*_ankle_pitch_joint$", 60.0, 4.3, 241.875, 0.17428608, None, None),
        (r".*_ankle_roll_joint$", 49.0, 2.4, 144.0, 0.0648, None, None),
        (r"^lumbar_(yaw|roll)_joint$", 120.0, 8.0, 150.0, 0.01, None, None),
        (r"^lumbar_pitch_joint$", 120.0, 8.0, 180.0, 0.01, None, None),
        (r".*_shoulder_(pitch|roll|yaw)_joint$", 35.0, 2.0, 20.0, 0.01, None, None),
        (r".*_elbow_(pitch|yaw)_joint$", 35.0, 2.0, 20.0, 0.01, None, None),
        (r".*_wrist_(pitch|roll)_joint$", 20.0, 1.0, 10.0, 0.01, None, None),
    ),
}

# 各关节动作缩放比例（严格同步自 f1_constants.py 的 F1_ACTION_SCALE）
ACTION_SCALE_BY_PROFILE: dict[str, tuple[tuple[str, float], ...]] = {
    "identified": (
        (r".*_hip_pitch_joint$", 0.25 * 130.0 / 70.0),
        (r".*_hip_roll_joint$", 0.25 * 130.0 / 70.0),
        (r".*_hip_yaw_joint$", 0.25 * 130.0 / 90.0),
        (r".*_knee_pitch_joint$", 0.25 * 130.0 / 90.0),
        (r".*_ankle_pitch_joint$", 0.25),
        (r".*_ankle_roll_joint$", 0.25),
        (r"^lumbar_(yaw|roll)_joint$", 0.25 * 150.0 / 120.0),
        (r"^lumbar_pitch_joint$", 0.25 * 180.0 / 120.0),
        (r".*_shoulder_.*_joint$", 0.25 * 20.0 / 35.0),
        (r".*_elbow_.*_joint$", 0.25 * 20.0 / 35.0),
        (r".*_wrist_.*_joint$", 0.25 * 10.0 / 20.0),
    ),
    "legacy": (
        (r".*_hip_pitch_joint$", 0.25 * 130.0 / 65.0),
        (r".*_hip_roll_joint$", 0.25 * 130.0 / 70.0),
        (r".*_hip_yaw_joint$", 0.25 * 130.0 / 90.0),
        (r".*_knee_pitch_joint$", 0.25 * 130.0 / 90.0),
        (r".*_ankle_pitch_joint$", 0.25),
        (r".*_ankle_roll_joint$", 0.25),
        (r"^lumbar_(yaw|roll)_joint$", 0.25 * 150.0 / 120.0),
        (r"^lumbar_pitch_joint$", 0.25 * 180.0 / 120.0),
        (r".*_shoulder_.*_joint$", 0.25 * 20.0 / 35.0),
        (r".*_elbow_.*_joint$", 0.25 * 20.0 / 35.0),
        (r".*_wrist_.*_joint$", 0.25 * 10.0 / 20.0),
    ),
}

# 站立默认姿态（严格同步自 f1_constants.py 的 STAND_KEYFRAME）
STAND_JOINT_POS: dict[str, float] = {
    "lumbar_yaw_joint": -0.041,
    "lumbar_roll_joint": -0.056,
    "lumbar_pitch_joint": 0.020,
    "left_shoulder_pitch_joint": 0.107,
    "left_shoulder_roll_joint": -0.273,
    "left_shoulder_yaw_joint": -0.350,
    "left_elbow_pitch_joint": 0.563,
    "left_elbow_yaw_joint": 0.223,
    "left_wrist_pitch_joint": 0.307,
    "left_wrist_roll_joint": -0.010,
    "right_shoulder_pitch_joint": 0.076,
    "right_shoulder_roll_joint": -0.270,
    "right_shoulder_yaw_joint": 0.339,
    "right_elbow_pitch_joint": 0.670,
    "right_elbow_yaw_joint": -0.089,
    "right_wrist_pitch_joint": -0.178,
    "right_wrist_roll_joint": 0.003,
    "left_hip_pitch_joint": 0.034,
    "left_hip_roll_joint": -0.063,
    "left_hip_yaw_joint": -0.101,
    "left_knee_pitch_joint": 0.000,
    "left_ankle_pitch_joint": -0.060,
    "left_ankle_roll_joint": 0.065,
    "right_hip_pitch_joint": 0.011,
    "right_hip_roll_joint": 0.095,
    "right_hip_yaw_joint": 0.000,
    "right_knee_pitch_joint": 0.046,
    "right_ankle_pitch_joint": -0.071,
    "right_ankle_roll_joint": 0.009,
}


def _erf_fast(x: np.ndarray) -> np.ndarray:
    """向量化高精度 erf 近似（Abramowitz & Stegun 7.1.26，最大误差 < 1.5e-7）。"""
    sign = np.sign(x)
    ax = np.abs(x).astype(np.float64)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    return (sign * (1.0 - poly * np.exp(-ax * ax))).astype(x.dtype)


def _gelu_fast(x: np.ndarray) -> np.ndarray:
    """精确 GELU 的快速向量化实现（替代 np.vectorize(math.erf)，提速 ~40x）。"""
    return 0.5 * x * (1.0 + _erf_fast(x * np.float32(0.7071067811865475)))


class FastVelocityPolicy:
    """预解析权重后的纯 numpy 速度策略推理器（与 MultiEncoderAE.forward 逐位等价）。"""

    def __init__(self, ckpt_path: Path) -> None:
        raw = ckpt_lib.load_state_dict(str(ckpt_path))
        weights = ckpt_lib.strip_index_suffix(raw)
        self.goal_mean = weights["goal_normalizers.velocity._mean"].astype(np.float32)
        self.goal_std = weights["goal_normalizers.velocity._std"].astype(np.float32)
        self.obs_mean = weights["obs_normalizer._mean"].astype(np.float32)
        self.obs_std = weights["obs_normalizer._std"].astype(np.float32)
        self.enc_layers = [
            (
                kind,
                None if p is None else (p[0].astype(np.float32), p[1].astype(np.float32)),
            )
            for kind, _, p in ckpt_lib.mlp_layers(weights, "encoders.velocity")
        ]
        self.dec_layers = [
            (
                kind,
                None if p is None else (p[0].astype(np.float32), p[1].astype(np.float32)),
            )
            for kind, _, p in ckpt_lib.mlp_layers(weights, "decoder")
        ]
        self.eps = np.float32(ckpt_lib.NORMALIZER_EPS)
        # 自动从权重形状识别观测模式（rep_state=68 或 proprio=93）与历史帧数 H
        self.obs_dim = int(self.obs_mean.shape[-1])
        enc_out_dim = int(self.enc_layers[-1][1][0].shape[0])
        dec_in_dim = int(self.dec_layers[0][1][0].shape[1])
        if (dec_in_dim - enc_out_dim) % self.obs_dim != 0:
            raise ValueError(
                f"无法推断 history_length: dec_in={dec_in_dim}, latent={enc_out_dim}, obs_dim={self.obs_dim}"
            )
        self.history_length = (dec_in_dim - enc_out_dim) // self.obs_dim
        self.obs_mode = "proprio" if self.obs_dim == 93 else "rep_state"

    @staticmethod
    def _run_mlp(x: np.ndarray, layers) -> np.ndarray:
        for kind, params in layers:
            if kind == "linear":
                x = x @ params[0].T + params[1]
            elif kind == "layernorm":
                mu = x.mean(axis=-1, keepdims=True)
                var = x.var(axis=-1, keepdims=True)
                x = ((x - mu) / np.sqrt(var + np.float32(1e-5))) * params[0] + params[1]
            else:
                x = _gelu_fast(x)
        return x

    def __call__(self, goal: np.ndarray, obs_window: np.ndarray) -> np.ndarray:
        """支持单帧 (obs_dim,) 或历史窗 (H, obs_dim)，与 MultiEncoderAE.forward 逐位等价。"""
        goal_n = (goal[None, :] - self.goal_mean) / (self.goal_std + self.eps)
        if obs_window.ndim == 1:
            obs_n = ((obs_window[None, :] - self.obs_mean) / (self.obs_std + self.eps)).reshape(1, -1)
        else:
            # (H, obs_dim) 按最后一维逐帧归一化后 frame-major 展平
            obs_n = ((obs_window - self.obs_mean) / (self.obs_std + self.eps)).reshape(1, -1)
        latent = np.tanh(self._run_mlp(goal_n, self.enc_layers))
        x = np.concatenate([latent, obs_n], axis=-1)
        return self._run_mlp(x, self.dec_layers)[0]


class SensorHistoryBuffer:
    """维护策略观测历史环：同时兼容 rep_state(68) 与真机 proprio(93 x H)。"""

    def __init__(self, obs_mode: str, history_length: int, default_q: np.ndarray) -> None:
        self.obs_mode = obs_mode
        self.history_length = history_length
        self.default_q = default_q.astype(np.float64)
        self.last_action = np.zeros(len(default_q), dtype=np.float32)
        self.ring: np.ndarray | None = None

    def reset(self) -> None:
        self.last_action[:] = 0.0
        self.ring = None

    def observe(self, data: mujoco.MjData) -> np.ndarray:
        rot = quat_mat(data.qpos[3:7])
        # MuJoCo 自由关节 qvel[3:6] 已在机体系，与 base_link 上的 imu_ang_vel 同源
        w_b = data.qvel[3:6].copy()
        g_b = rot.T @ np.array([0.0, 0.0, -1.0])
        if self.obs_mode == "proprio":
            # 纯真机传感器观测：[g_b(3), w_b(3), qj_rel(29), vj(29), last_action(29)] = 93 维
            frame = np.concatenate(
                [g_b, w_b, data.qpos[7:36] - self.default_q, data.qvel[6:35], self.last_action]
            ).astype(np.float32)
        else:
            v_b = rot.T @ data.qvel[0:3]
            frame = np.concatenate(
                [[data.qpos[2]], g_b, v_b, w_b, data.qpos[7:36], data.qvel[6:35]]
            ).astype(np.float32)

        if self.history_length == 1:
            return frame
        if self.ring is None:
            # 首帧复制填满历史环，对齐 SuperMimicRunner._seed_sim_history
            self.ring = np.repeat(frame[None, :], self.history_length, axis=0)
        else:
            self.ring = np.concatenate([self.ring[1:], frame[None, :]], axis=0)
        return self.ring

    def record_action(self, action: np.ndarray) -> None:
        self.last_action = action.astype(np.float32, copy=True)


def quat_mat(q: np.ndarray) -> np.ndarray:
    """wxyz 四元数转 3x3 旋转矩阵（body -> world）。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def match_spec(name: str, table: tuple) -> tuple:
    """按正则表匹配关节参数。"""
    for row in table:
        if re.fullmatch(row[0], name):
            return row
    raise KeyError(f"未在参数表中找到关节: {name}")


def build_f1_model(
    xml_path: Path, timestep: float = 0.005, physics_profile: str = "identified"
):
    """构建与 mjlab F1 flat tracking 环境物理等价的 MuJoCo 模型。"""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    # 同步 mjlab SimCfg 与 f1/env_cfgs.py（ls_iterations=40）
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 10
    spec.option.ls_iterations = 40
    spec.option.impratio = 1.0

    # 添加蓝灰棋盘格反光地面与顶光，视觉风格与云端 mjlab 回放一致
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
    floor.group = 2  # 放进 group 2，渲染时隐藏 group 0 碰撞凸包但保留地面与 visual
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

    # 配置 FULL_COLLISION_WITHOUT_SELF（与 f1_constants.py 严格一致）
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

    # 按 MJCF 原始 hinge 顺序挂载 29 个隐式位置伺服执行器，并覆盖关节惯量/干摩擦/粘滞阻尼
    actuator_specs = ACTUATOR_SPECS_BY_PROFILE[physics_profile]
    scale_specs = ACTION_SCALE_BY_PROFILE[physics_profile]
    hinge_names: list[str] = []
    armatures: list[float] = []
    frictions: list[float | None] = []
    viscous_list: list[float | None] = []
    action_scales: list[float] = []
    default_q: list[float] = []
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        jname = joint.name
        _, kp, kd, effort, armature, frictionloss, viscous_damping = match_spec(
            jname, actuator_specs
        )
        _, scale = match_spec(jname, scale_specs)

        act = spec.add_actuator()
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.target = jname
        act.name = f"motor_{jname}"
        act.set_to_position(kp, kd)
        act.gear = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        act.forcelimited = True
        act.forcerange = np.array([-effort, effort])

        hinge_names.append(jname)
        armatures.append(armature)
        frictions.append(frictionloss)
        viscous_list.append(viscous_damping)
        action_scales.append(scale)
        default_q.append(STAND_JOINT_POS[jname])

    assert len(hinge_names) == 29, f"期望 29 个铰链关节，实际 {len(hinge_names)}"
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

    return (
        model,
        hinge_names,
        np.asarray(default_q, dtype=np.float64),
        np.asarray(action_scales, dtype=np.float64),
    )


def collect_foot_meshes(model: mujoco.MjModel) -> list[tuple[int, np.ndarray]]:
    """提取 4 个脚底碰撞网格的局部顶点，用于精确落地高度求解。"""
    parts: list[tuple[int, np.ndarray]] = []
    for name in FOOT_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        mesh_id = model.geom_dataid[gid]
        adr, num = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        parts.append((gid, model.mesh_vert[adr : adr + num].copy()))
    return parts


def place_on_floor(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_parts: list[tuple[int, np.ndarray]],
    q_joint: np.ndarray,
    root_quat: np.ndarray | None = None,
    z_guess: float = 0.61,
) -> float:
    """通过脚底网格世界坐标最低点迭代求解，使机器人双脚轻触地面（z_min = 0.001 m）。"""
    data.qpos[:] = 0.0
    data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0]) if root_quat is None else root_quat
    data.qpos[7:36] = q_joint
    data.qvel[:] = 0.0
    z = float(z_guess)
    for _ in range(20):
        data.qpos[2] = z
        mujoco.mj_forward(model, data)
        low = np.inf
        for gid, verts in foot_parts:
            world = verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
            low = min(low, float(world[:, 2].min()))
        if abs(low - 0.001) < 1e-4:
            break
        z += 0.001 - low
    data.qpos[2] = z
    mujoco.mj_forward(model, data)
    return z


def load_initial_pose(
    spawn: str, packed_dir: Path, default_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, str]:
    """加载初始站姿（优先使用 packed 第 0 帧以对齐云端 sampling_mode=start）。"""
    if spawn == "clip0" and (packed_dir / "joint_pos.npy").exists():
        jp = np.load(packed_dir / "joint_pos.npy", mmap_mode="r")[0].astype(np.float64)
        rp = np.load(packed_dir / "root_pos_w.npy", mmap_mode="r")[0].astype(np.float64)
        rq = np.load(packed_dir / "root_quat_w.npy", mmap_mode="r")[0].astype(np.float64)
        rq = rq / max(np.linalg.norm(rq), 1e-8)
        return jp.copy(), rq.copy(), float(rp[2]), "packed[0]"
    return default_q.copy(), np.array([1.0, 0.0, 0.0, 0.0]), 0.61, "STAND_KEYFRAME"


def draw_overlay(frame: np.ndarray, lines: list[str], scale: int = 1) -> np.ndarray:
    """在左上角绘制半透明黑底白字 HUD，格式与云端 replay_headless.py 完全一致。"""
    font = ImageFont.load_default()
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    metas = []
    for line in lines:
        box = probe.textbbox((0, 0), line, font=font)
        metas.append((line, box[2] - box[0], box[3] - box[1]))
    width = max(m[1] for m in metas) + 6
    height = sum(m[2] + 5 for m in metas) + 3
    strip = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(strip)
    y = 2
    for line, _, hh in metas:
        draw.text((3, y), line, fill=255, font=font)
        y += hh + 5
    if scale > 1:
        strip = strip.resize((width * scale, height * scale), Image.NEAREST)
    mask = np.asarray(strip, dtype=np.float32) / 255.0
    h = min(mask.shape[0], frame.shape[0])
    w = min(mask.shape[1], frame.shape[1])
    region = frame[:h, :w].astype(np.float32)
    frame[:h, :w] = np.where(mask[:h, :w, None] > 0.5, 235.0, region * 0.25).astype(
        np.uint8
    )
    return frame


def parse_script(text: str) -> list[tuple[float, float, float]]:
    """解析 'vx,vy,wz:vx,vy,wz:...' 速度指令脚本。"""
    cmds: list[tuple[float, float, float]] = []
    for chunk in text.replace(";", ":").split(":"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(v) for v in chunk.split(",")]
        if len(vals) != 3:
            raise ValueError(f"速度项格式必须为 vx,vy,wz: {chunk!r}")
        cmds.append((vals[0], vals[1], vals[2]))
    return cmds


class LumbarZeroEffortGuard:
    """Latch zero actuator effort after the deployment lumbar limit is held for 10 ms."""

    # Match the measured angle limits in the super_29 deployment package.
    LIMITS = (
        ("lumbar_roll_joint", -0.28, 0.28),
        ("lumbar_pitch_joint", -0.16, 0.65),
    )

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.limits = [
            (name, int(model.joint(name).qposadr[0]), lower, upper)
            for name, lower, upper in self.LIMITS
        ]
        self.required_samples = int(np.ceil(0.010 / model.opt.timestep - 1e-12))
        self.start_time = data.time
        self.fault_time_s: float | None = None
        self.contact_samples = 0

    @property
    def latched(self) -> bool:
        return self.fault_time_s is not None

    @contextmanager
    def _without_actuation(self):
        flags = self.model.opt.disableflags
        self.data.ctrl.fill(0.0)
        self.model.opt.disableflags = flags | int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        try:
            yield
        finally:
            self.model.opt.disableflags = flags

    def step(self) -> None:
        if self.latched:
            with self._without_actuation():
                mujoco.mj_step(self.model, self.data)
            return

        mujoco.mj_step(self.model, self.data)
        exceeded = [
            (name, self.data.qpos[index])
            for name, index, lower, upper in self.limits
            if self.data.qpos[index] <= lower or self.data.qpos[index] >= upper
        ]
        self.contact_samples = self.contact_samples + 1 if exceeded else 0
        if self.contact_samples >= self.required_samples:
            self.fault_time_s = float(self.data.time - self.start_time)
            with self._without_actuation():
                mujoco.mj_forward(self.model, self.data)
            joints = ", ".join(f"{name}={angle:+.4f} rad" for name, angle in exceeded)
            print(f"[local-replay] ZERO EFFORT latched at {self.fault_time_s:.3f}s ({joints})", flush=True)


def run_segment(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy: FastVelocityPolicy,
    renderer: mujoco.Renderer | None,
    scene_opt: mujoco.MjvOption,
    cam: mujoco.MjvCamera,
    track_body_id: int,
    foot_parts: list[tuple[int, np.ndarray]],
    default_q: np.ndarray,
    action_scale: np.ndarray,
    init_q: np.ndarray,
    init_quat: np.ndarray,
    init_z: float,
    cmd: tuple[float, float, float],
    steps: int,
    substeps: int,
    record_video: bool,
    overlay_enabled: bool,
) -> tuple[dict, list[np.ndarray]]:
    """执行单段固定三轴速度指令闭环仿真，并返回统计指标与渲染帧列表。"""
    place_on_floor(model, data, foot_parts, init_q, init_quat, init_z)
    data.ctrl[:] = default_q
    goal = np.asarray(cmd, dtype=np.float32)

    frames: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    vx_list, vy_list, wz_list, z_list, tilt_list = [], [], [], [], []
    resets = 0
    obs_buf = SensorHistoryBuffer(policy.obs_mode, policy.history_length, default_q)
    guard = LumbarZeroEffortGuard(model, data)

    for step in range(steps):
        if not guard.latched:
            obs_in = obs_buf.observe(data)
            action = policy(goal, obs_in)
            obs_buf.record_action(action)
            data.ctrl[:] = default_q + action_scale * action.astype(np.float64)
        for _ in range(substeps):
            guard.step()

        # 采集执行完本步后的机体系速度、高度与躯干倾角
        rot_after = quat_mat(data.qpos[3:7])
        lin_b = rot_after.T @ data.qvel[0:3]
        ang_b = data.qvel[3:6]
        act_vx, act_vy, act_wz = float(lin_b[0]), float(lin_b[1]), float(ang_b[2])
        rz = float(data.qpos[2])
        q_wxyz = data.qpos[3:7]
        gz = max(-1.0, min(1.0, 1.0 - 2.0 * float(q_wxyz[1] ** 2 + q_wxyz[2] ** 2)))
        tilt_deg = float(np.degrees(np.arccos(gz)))

        vx_list.append(act_vx)
        vy_list.append(act_vy)
        wz_list.append(act_wz)
        z_list.append(rz)
        tilt_list.append(tilt_deg)
        positions.append(data.qpos[0:2].copy())

        # 跌倒检测（对齐 tracking 终止门限：倾角 > 60° 或 骨盆高度 < 0.30 m）
        if not guard.latched and (tilt_deg > 60.0 or rz < 0.30):
            resets += 1
            place_on_floor(model, data, foot_parts, init_q, init_quat, init_z)
            data.ctrl[:] = default_q
            obs_buf.reset()
            guard.contact_samples = 0

        if record_video and renderer is not None:
            cam.lookat[:] = data.xpos[track_body_id]
            cam.lookat[2] = max(0.55, float(data.xpos[track_body_id, 2]))
            renderer.update_scene(data, camera=cam, scene_option=scene_opt)
            frame = renderer.render().copy()
            if overlay_enabled:
                frame = draw_overlay(
                    frame,
                    [
                        f"CMD  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}",
                        f"ACT  vx {act_vx:+.2f}  vy {act_vy:+.2f}  wz {act_wz:+.2f}",
                        f"t={step * 0.02:5.2f}s/{steps * 0.02:.1f}s  z={rz:.2f}m  "
                        f"tilt={tilt_deg:4.1f}deg  resets={resets}"
                        + ("  ZERO EFFORT" if guard.latched else "  [local]"),
                    ],
                    scale=1,
                )
            frames.append(frame)

    arr = np.stack(positions)
    deltas = np.linalg.norm(np.diff(arr, axis=0), axis=1) if len(arr) > 1 else np.zeros(1)
    duration = max((len(arr) - 1) * 0.02, 1e-6)
    skip = 50 if len(vx_list) > 100 else 0
    stats = {
        "resets": resets,
        "zero_effort_latched": guard.latched,
        "zero_effort_time_s": guard.fault_time_s,
        "min_z_m": float(np.min(z_list)),
        "max_tilt_deg": float(np.max(tilt_list)),
        "mean_vx_mps": float(np.mean(vx_list[skip:])),
        "mean_vy_mps": float(np.mean(vy_list[skip:])),
        "mean_wz_rads": float(np.mean(wz_list[skip:])),
        "mean_speed_mps": float(deltas.sum() / duration),
        "displacement_m": float(np.linalg.norm(arr[-1] - arr[0])) if len(arr) > 1 else 0.0,
    }
    return stats, frames


def run_continuous(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy: FastVelocityPolicy,
    renderer: mujoco.Renderer,
    scene_opt: mujoco.MjvOption,
    cam: mujoco.MjvCamera,
    track_body_id: int,
    foot_parts: list[tuple[int, np.ndarray]],
    default_q: np.ndarray,
    action_scale: np.ndarray,
    init_q: np.ndarray,
    init_quat: np.ndarray,
    init_z: float,
    cmds: list[tuple[float, float, float]],
    steps_per_stage: int,
    substeps: int,
    fps: int,
    video_path: Path,
    overlay_enabled: bool,
) -> list[dict]:
    """在单条连续视频中依次切换多组速度指令（挡位之间不重置机器人，真实模拟连续推油门）。"""
    place_on_floor(model, data, foot_parts, init_q, init_quat, init_z)
    data.ctrl[:] = default_q

    total_steps = len(cmds) * steps_per_stage
    total_sec = total_steps * 0.02
    stage_sec = steps_per_stage * 0.02
    stage_rows: list[dict] = []
    total_resets = 0
    global_step = 0
    obs_buf = SensorHistoryBuffer(policy.obs_mode, policy.history_length, default_q)
    guard = LumbarZeroEffortGuard(model, data)

    writer = imageio.get_writer(
        str(video_path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    )
    try:
        for stage_idx, cmd in enumerate(cmds):
            goal = np.asarray(cmd, dtype=np.float32)
            vx_list, vy_list, wz_list, z_list, tilt_list = [], [], [], [], []
            positions: list[np.ndarray] = []
            stage_resets = 0

            for local_step in range(steps_per_stage):
                if not guard.latched:
                    obs_in = obs_buf.observe(data)
                    action = policy(goal, obs_in)
                    obs_buf.record_action(action)
                    data.ctrl[:] = default_q + action_scale * action.astype(np.float64)
                for _ in range(substeps):
                    guard.step()

                rot_after = quat_mat(data.qpos[3:7])
                lin_b = rot_after.T @ data.qvel[0:3]
                ang_b = data.qvel[3:6]
                act_vx, act_vy, act_wz = float(lin_b[0]), float(lin_b[1]), float(ang_b[2])
                rz = float(data.qpos[2])
                q_wxyz = data.qpos[3:7]
                gz = max(-1.0, min(1.0, 1.0 - 2.0 * float(q_wxyz[1] ** 2 + q_wxyz[2] ** 2)))
                tilt_deg = float(np.degrees(np.arccos(gz)))

                vx_list.append(act_vx)
                vy_list.append(act_vy)
                wz_list.append(act_wz)
                z_list.append(rz)
                tilt_list.append(tilt_deg)
                positions.append(data.qpos[0:2].copy())

                if not guard.latched and (tilt_deg > 60.0 or rz < 0.30):
                    stage_resets += 1
                    total_resets += 1
                    place_on_floor(model, data, foot_parts, init_q, init_quat, init_z)
                    data.ctrl[:] = default_q
                    obs_buf.reset()
                    guard.contact_samples = 0

                cam.lookat[:] = data.xpos[track_body_id]
                cam.lookat[2] = max(0.55, float(data.xpos[track_body_id, 2]))
                renderer.update_scene(data, camera=cam, scene_option=scene_opt)
                frame = renderer.render().copy()
                if overlay_enabled:
                    # 显示当前挡位最近 1 s 滑动均值便于肉眼读稳态速度
                    win = vx_list[max(0, len(vx_list) - 50) :]
                    vx_smooth = float(np.mean(win))
                    frame = draw_overlay(
                        frame,
                        [
                            f"STAGE {stage_idx + 1}/{len(cmds)}   CMD  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}",
                            f"ACT  vx {act_vx:+.2f} (1s avg {vx_smooth:+.2f})  vy {act_vy:+.2f}  wz {act_wz:+.2f}",
                            f"t={global_step * 0.02:5.2f}s/{total_sec:.1f}s  "
                            f"stage_t={local_step * 0.02:4.1f}s/{stage_sec:.1f}s  "
                            f"z={rz:.2f}m  tilt={tilt_deg:4.1f}deg  resets={total_resets}"
                            + ("  ZERO EFFORT" if guard.latched else ""),
                        ],
                        scale=1,
                    )
                writer.append_data(frame)
                global_step += 1

            arr = np.stack(positions)
            disp = float(np.linalg.norm(arr[-1] - arr[0])) if len(arr) > 1 else 0.0
            skip = 50 if len(vx_list) > 100 else 0
            mean_vx = float(np.mean(vx_list[skip:]))
            std_vx = float(np.std(vx_list[skip:]))
            mean_vy = float(np.mean(vy_list[skip:]))
            mean_wz = float(np.mean(wz_list[skip:]))
            min_z = float(np.min(z_list))
            max_tilt = float(np.max(tilt_list))
            print(
                f"[sweep] stage {stage_idx + 1}/{len(cmds)} cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) "
                f"t=[{stage_idx * stage_sec:4.1f}s..{(stage_idx + 1) * stage_sec:4.1f}s]: "
                f"resets={stage_resets} zero_effort={guard.latched} min_z={min_z:.3f}m tilt={max_tilt:4.1f}deg "
                f"act_vx={mean_vx:+.3f}+/-{std_vx:.3f} vy={mean_vy:+.3f} wz={mean_wz:+.3f} disp={disp:.2f}m",
                flush=True,
            )
            stage_rows.append(
                {
                    "stage": stage_idx + 1,
                    "t_start_s": f"{stage_idx * stage_sec:.1f}",
                    "t_end_s": f"{(stage_idx + 1) * stage_sec:.1f}",
                    "cmd_vx": f"{cmd[0]:+.2f}",
                    "cmd_vy": f"{cmd[1]:+.2f}",
                    "cmd_wz": f"{cmd[2]:+.2f}",
                    "resets": stage_resets,
                    "zero_effort_latched": guard.latched,
                    "zero_effort_time_s": guard.fault_time_s,
                    "min_z_m": f"{min_z:.3f}",
                    "max_tilt_deg": f"{max_tilt:.1f}",
                    "mean_vx_mps": f"{mean_vx:+.3f}",
                    "std_vx_mps": f"{std_vx:.3f}",
                    "mean_vy_mps": f"{mean_vy:+.3f}",
                    "mean_wz_rads": f"{mean_wz:+.3f}",
                    "displacement_m": f"{disp:.2f}",
                }
            )
    finally:
        writer.close()
    return stage_rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="SuperMimic actor.pt 路径")
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML, help="F1 MJCF 路径")
    ap.add_argument("--packed", type=Path, default=DEFAULT_PACKED, help="packed 数据集目录（用于 clip0 初始姿态）")
    ap.add_argument("--script", default=DEFAULT_VELOCITY_SCRIPT, help="三轴速度指令列表（冒号分隔）")
    ap.add_argument("--steps", type=int, default=300, help="每段仿真步数（50 Hz，300 步 = 6.0 s）")
    ap.add_argument("--out", type=Path, required=True, help="输出目录")
    ap.add_argument("--width", type=int, default=640, help="视频宽度")
    ap.add_argument("--height", type=int, default=480, help="视频高度")
    ap.add_argument("--fps", type=int, default=50, help="输出视频帧率")
    ap.add_argument("--spawn", choices=["clip0", "stand"], default="clip0", help="初始姿态来源")
    ap.add_argument(
        "--physics-profile",
        choices=["identified", "legacy"],
        default="identified",
        help="物理参数版本：identified=第一层真机辨识参数，legacy=exp_sm_f1_3 旧参数",
    )
    ap.add_argument("--continuous", action="store_true", help="连续扫描模式：将所有速度挡位录制在同一条视频中且中间不重置")
    ap.add_argument("--video-name", default="velocity_sweep.mp4", help="连续模式下的输出视频文件名")
    ap.add_argument("--skip-existing", action="store_true", help="已有 .mp4 的段跳过写视频（仍跑数值对拍）")
    ap.add_argument("--no-overlay", action="store_true", help="关闭左上角 HUD 叠加文字")
    ap.add_argument("--compare-csv", type=Path, default=None, help="可选：与云端 replay_summary.csv 逐段对拍")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[local-replay] 加载策略权重: {args.ckpt}", flush=True)
    policy = FastVelocityPolicy(args.ckpt)
    model, hinge_names, default_q, action_scale = build_f1_model(
        args.xml, physics_profile=args.physics_profile
    )
    data = mujoco.MjData(model)
    foot_parts = collect_foot_meshes(model)
    init_q, init_quat, init_z, spawn_src = load_initial_pose(args.spawn, args.packed, default_q)
    substeps = int(round(0.02 / model.opt.timestep))
    print(
        f"[local-replay] F1 模型就绪 ({args.physics_profile}): nq={model.nq} nv={model.nv} nu={model.nu} "
        f"dt={model.opt.timestep} substeps={substeps} spawn={spawn_src}",
        flush=True,
    )

    # 配置离屏渲染器（隐藏 group 0 碰撞凸包，保留 group 1 视觉网格与 group 2 棋盘格地面）
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    scene_opt = mujoco.MjvOption()
    scene_opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.45
    cam.azimuth = 140.0
    cam.elevation = -16.0
    track_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lumbar_pitch_link")

    # 读取云端基准表（若存在）用于同屏对拍
    cloud_map: dict[str, dict] = {}
    compare_csv = args.compare_csv or (args.out / "replay_summary.csv")
    if compare_csv.exists():
        with compare_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                cloud_map[row["segment"]] = row

    cmds = parse_script(args.script)

    if args.continuous:
        video_path = args.out / args.video_name
        stage_rows = run_continuous(
            model=model,
            data=data,
            policy=policy,
            renderer=renderer,
            scene_opt=scene_opt,
            cam=cam,
            track_body_id=track_body_id,
            foot_parts=foot_parts,
            default_q=default_q,
            action_scale=action_scale,
            init_q=init_q,
            init_quat=init_quat,
            init_z=init_z,
            cmds=cmds,
            steps_per_stage=args.steps,
            substeps=substeps,
            fps=args.fps,
            video_path=video_path,
            overlay_enabled=not args.no_overlay,
        )
        renderer.close()
        csv_out = video_path.with_suffix(".csv")
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(stage_rows[0].keys()))
            w.writeheader()
            w.writerows(stage_rows)
        print(
            f"[local-replay] 连续扫描完成！耗时 {time.perf_counter() - t0:.1f}s，"
            f"视频 -> {video_path} ({video_path.stat().st_size / (1024 * 1024):.2f} MB)，"
            f"统计 -> {csv_out}",
            flush=True,
        )
        return 0

    local_rows: list[dict] = []
    written_videos: list[str] = []

    for idx, cmd in enumerate(cmds):
        seg_name = f"vel_{idx:02d}_{cmd[0]:+.2f}_{cmd[1]:+.2f}_{cmd[2]:+.2f}"
        video_path = args.out / f"{seg_name}.mp4"
        need_video = not (args.skip_existing and video_path.exists() and video_path.stat().st_size > 10000)

        seg_t0 = time.perf_counter()
        stats, frames = run_segment(
            model=model,
            data=data,
            policy=policy,
            renderer=renderer if need_video else None,
            scene_opt=scene_opt,
            cam=cam,
            track_body_id=track_body_id,
            foot_parts=foot_parts,
            default_q=default_q,
            action_scale=action_scale,
            init_q=init_q,
            init_quat=init_quat,
            init_z=init_z,
            cmd=cmd,
            steps=args.steps,
            substeps=substeps,
            record_video=need_video,
            overlay_enabled=not args.no_overlay,
        )
        dt_seg = time.perf_counter() - seg_t0

        video_source = "cloud"
        if need_video and frames:
            imageio.mimsave(
                str(video_path),
                frames,
                fps=args.fps,
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )
            written_videos.append(video_path.name)
            video_source = "local"

        cloud = cloud_map.get(seg_name)
        cmp_txt = ""
        if cloud:
            cmp_txt = (
                f" | cloud=({cloud['mean_vx_mps']},{cloud['mean_vy_mps']},{cloud['mean_wz_rads']})"
            )
        print(
            f"[local-replay] {seg_name} [{video_source:5s}] ({dt_seg:4.1f}s): "
            f"resets={stats['resets']} zero_effort={stats['zero_effort_latched']} "
            f"min_z={stats['min_z_m']:.3f}m tilt={stats['max_tilt_deg']:4.1f}deg "
            f"local=({stats['mean_vx_mps']:+.3f},{stats['mean_vy_mps']:+.3f},{stats['mean_wz_rads']:+.3f})"
            f"{cmp_txt}",
            flush=True,
        )

        local_rows.append(
            {
                "segment": seg_name,
                "cmd": f"{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}",
                "video_source": video_source,
                "resets": stats["resets"],
                "zero_effort_latched": stats["zero_effort_latched"],
                "zero_effort_time_s": stats["zero_effort_time_s"],
                "min_z_m": f"{stats['min_z_m']:.3f}",
                "max_tilt_deg": f"{stats['max_tilt_deg']:.1f}",
                "local_vx_mps": f"{stats['mean_vx_mps']:+.3f}",
                "local_vy_mps": f"{stats['mean_vy_mps']:+.3f}",
                "local_wz_rads": f"{stats['mean_wz_rads']:+.3f}",
                "cloud_vx_mps": cloud["mean_vx_mps"] if cloud else "",
                "cloud_vy_mps": cloud["mean_vy_mps"] if cloud else "",
                "cloud_wz_rads": cloud["mean_wz_rads"] if cloud else "",
                "displacement_m": f"{stats['displacement_m']:.2f}",
                "video": video_path.name,
            }
        )

    renderer.close()

    # 写出本地对拍表（不覆盖云端原始 replay_summary.csv）
    compare_out = args.out / "replay_local_compare.csv"
    with compare_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(local_rows[0].keys()))
        w.writeheader()
        w.writerows(local_rows)

    print(
        f"[local-replay] 完成！共耗时 {time.perf_counter() - t0:.1f}s，"
        f"本次新写入 {len(written_videos)} 条视频，对拍表 -> {compare_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
