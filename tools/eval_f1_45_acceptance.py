#!/usr/bin/env python3
"""exp_sm_f1_4.5 第 5 节统一离线验收脚本（1 kHz 真机等效 MuJoCo 闭环）。

完整复用 `replay_f1_rt_deploy_sim.py` 与 `stress_f1_rt_overload.py` 的真机等效链路：
  - 1.5 s `pd_stand` 预站 + RT 接管 200 ms 线性交接 + 50 Hz ONNX 推理（含策略延迟）；
  - 门控 Mahony 重力估计 + 胸部->骨盆运动学反算 + 1 kHz 并联脚踝耦合软墙；
  - 腰部解耦防抖保护 + 倾角保护 + `ankle_f1.yaml` 并联脚踝 FK 奇异/越表保护。

覆盖第 5 节全部验收工况与负载指标：
  1. `zero_wait_10s`：10 s 零速接管（单列前 5 s 历史窗口、上身前倾、腰前弯、0.2~1.0 s 质心前移、双脚同时抬跟）；
  2. `rt_start_stop`：0 -> 0.60 m/s 起步（5 s）+ 回零站稳（10 s），检查首步响应/趾跟差/接触拖地、摆动净空、回零 3~10 s 姿态、稳定用时与制动距离；
  3. `cruise_60s`：0.60 m/s 持续长走 60 s（稳态均速、中途停顿、前进距离、横漂、偏航、左右支撑对称性、步频、上身摆动）；
  4. `stop_go_10x`：0 <-> 0.60 m/s 连续 10 次起停切换（10/10 起停成功率、拖地与负载）；
  5. `fast_0p80_20s` / `fast_1p00_20s`：0.80 / 1.00 m/s 快走各 20 s；
  6. `omni_regression`：后退(-0.30)、左右侧移(±0.30)、左右转向(±0.80) 能力回归；
  7. 压力测试矩阵：`combined`、`hard_contact`、`leg056_ank+050`、`no_imu_bias`、`pitch_pair_only` 等（复用 `stress_f1_rt_overload.PROFILES`，支持历史与独立新种子）；
  8. 全执行器 1 kHz 负载：八个髋膝轴（需求/实际峰值、P95、超 100 N·m 及超额定限值时长、峰值关节）、并联脚踝 4 单电机（基于 `ankle_f1.yaml` 闭链雅可比映射）、腰部 3 轴与其他上身执行器，以及基于 MuJoCo 接触的真实拖地/滑移核查。

示例用法（仓库根目录运行）：
  python -B tools/eval_f1_45_acceptance.py --models 4.2 4.4 --suite quick --out czy/sm_exp/artifacts/eval_45_baseline
  python -B tools/eval_f1_45_acceptance.py --models 4.2 4.4 models/xxx/actor.pt --suite standard --seeds 17 42 93 --out czy/sm_exp/artifacts/eval_45_full
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
import yaml

REPO = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import replay_f1_rt_deploy_sim as sim  # noqa: E402
import stress_f1_rt_overload as stress  # noqa: E402
from replay_f1_velocity_local import (  # noqa: E402
    DEFAULT_XML,
    collect_foot_meshes,
    place_on_floor,
    quat_mat,
)


# 扩展标称 0° 偏置档位，与 stress_f1_rt_overload.PROFILES 保持统一口径
EXTRA_PROFILES: dict[str, stress.Profile] = {
    "nominal_0deg": stress.Profile(pitch_bias_deg=0.0),
    "nominal_3p5deg": stress.Profile(pitch_bias_deg=3.5),
}
ALL_PROFILES: dict[str, stress.Profile] = {**EXTRA_PROFILES, **stress.PROFILES}


@dataclass(frozen=True)
class Segment:
    """单段速度指令配置。"""

    label: str
    duration_s: float
    cmd: tuple[float, float, float]


@dataclass(frozen=True)
class ScenarioSpec:
    """单个离线验收工况定义。"""

    name: str
    kind: str  # zero_wait | rt_start_stop | cruise_60s | stop_go_10x | fast_walk | omni | stress
    profile: str
    segments: tuple[Segment, ...]
    forward_limit: float = 1.10
    cmd_slew_x: float = 0.50
    description: str = ""


def _build_stop_go_10x_segments() -> tuple[Segment, ...]:
    """构建 0 <-> 0.60 m/s 连续 10 次起停切换时间表（总计 66 s）。"""
    segs: list[Segment] = [Segment("wait_init", 2.0, (0.0, 0.0, 0.0))]
    for idx in range(1, 11):
        segs.append(Segment(f"go_{idx:02d}", 3.5, (0.60, 0.0, 0.0)))
        segs.append(Segment(f"stop_{idx:02d}", 2.5, (0.0, 0.0, 0.0)))
    segs.append(Segment("settle_final", 4.0, (0.0, 0.0, 0.0)))
    return tuple(segs)


def build_scenario_catalog() -> dict[str, ScenarioSpec]:
    """返回第 5 节全部标准验收工况目录。"""
    catalog: dict[str, ScenarioSpec] = {
        "zero_wait_10s": ScenarioSpec(
            name="zero_wait_10s",
            kind="zero_wait",
            profile="nominal_0deg",
            segments=(Segment("wait", 10.0, (0.0, 0.0, 0.0)),),
            description="标称接管后零速保持 10 s（同步统计前 5 s 历史窗口）",
        ),
        "zero_wait_10s_bias3p5": ScenarioSpec(
            name="zero_wait_10s_bias3p5",
            kind="zero_wait",
            profile="nominal_3p5deg",
            segments=(Segment("wait", 10.0, (0.0, 0.0, 0.0)),),
            description="真机 +3.5° 俯仰偏置下零速保持 10 s",
        ),
        "rt_start_stop": ScenarioSpec(
            name="rt_start_stop",
            kind="rt_start_stop",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 5.0, (0.0, 0.0, 0.0)),
                Segment("forward", 5.0, (0.60, 0.0, 0.0)),
                Segment("settle", 10.0, (0.0, 0.0, 0.0)),
            ),
            description="标称 5 s 等待 -> 0.60 m/s 5 s -> 回零 10 s（首步净空/接触 + 回零 3~10 s）",
        ),
        "rt_start_stop_bias3p5": ScenarioSpec(
            name="rt_start_stop_bias3p5",
            kind="rt_start_stop",
            profile="nominal_3p5deg",
            segments=(
                Segment("wait", 5.0, (0.0, 0.0, 0.0)),
                Segment("forward", 5.0, (0.60, 0.0, 0.0)),
                Segment("settle", 10.0, (0.0, 0.0, 0.0)),
            ),
            description="+3.5° 偏置下 5 s 等待 -> 0.60 m/s 5 s -> 回零 10 s",
        ),
        "cruise_60s": ScenarioSpec(
            name="cruise_60s",
            kind="cruise_60s",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 2.0, (0.0, 0.0, 0.0)),
                Segment("forward", 60.0, (0.60, 0.0, 0.0)),
                Segment("settle", 5.0, (0.0, 0.0, 0.0)),
            ),
            description="标称 0.60 m/s 持续长走 60 s + 回零 5 s",
        ),
        "stop_go_10x": ScenarioSpec(
            name="stop_go_10x",
            kind="stop_go_10x",
            profile="nominal_0deg",
            segments=_build_stop_go_10x_segments(),
            description="0 <-> 0.60 m/s 连续 10 次起停切换",
        ),
        "fast_0p80_20s": ScenarioSpec(
            name="fast_0p80_20s",
            kind="fast_walk",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 2.0, (0.0, 0.0, 0.0)),
                Segment("forward", 20.0, (0.80, 0.0, 0.0)),
                Segment("settle", 5.0, (0.0, 0.0, 0.0)),
            ),
            description="标称 0.80 m/s 快走 20 s + 回零 5 s",
        ),
        "fast_1p00_20s": ScenarioSpec(
            name="fast_1p00_20s",
            kind="fast_walk",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 2.0, (0.0, 0.0, 0.0)),
                Segment("forward", 20.0, (1.00, 0.0, 0.0)),
                Segment("settle", 5.0, (0.0, 0.0, 0.0)),
            ),
            description="标称 1.00 m/s 快走 20 s + 回零 5 s",
        ),
        "omni_back": ScenarioSpec(
            name="omni_back",
            kind="omni",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 1.5, (0.0, 0.0, 0.0)),
                Segment("move", 5.0, (-0.30, 0.0, 0.0)),
                Segment("settle", 3.0, (0.0, 0.0, 0.0)),
            ),
            description="后退 -0.30 m/s 能力回归",
        ),
        "omni_side_left": ScenarioSpec(
            name="omni_side_left",
            kind="omni",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 1.5, (0.0, 0.0, 0.0)),
                Segment("move", 5.0, (0.0, 0.30, 0.0)),
                Segment("settle", 3.0, (0.0, 0.0, 0.0)),
            ),
            description="左侧移 +0.30 m/s 能力回归",
        ),
        "omni_side_right": ScenarioSpec(
            name="omni_side_right",
            kind="omni",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 1.5, (0.0, 0.0, 0.0)),
                Segment("move", 5.0, (0.0, -0.30, 0.0)),
                Segment("settle", 3.0, (0.0, 0.0, 0.0)),
            ),
            description="右侧移 -0.30 m/s 能力回归",
        ),
        "omni_yaw_left": ScenarioSpec(
            name="omni_yaw_left",
            kind="omni",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 1.5, (0.0, 0.0, 0.0)),
                Segment("move", 5.0, (0.0, 0.0, 0.80)),
                Segment("settle", 3.0, (0.0, 0.0, 0.0)),
            ),
            description="左转 +0.80 rad/s 能力回归",
        ),
        "omni_yaw_right": ScenarioSpec(
            name="omni_yaw_right",
            kind="omni",
            profile="nominal_0deg",
            segments=(
                Segment("wait", 1.5, (0.0, 0.0, 0.0)),
                Segment("move", 5.0, (0.0, 0.0, -0.80)),
                Segment("settle", 3.0, (0.0, 0.0, 0.0)),
            ),
            description="右转 -0.80 rad/s 能力回归",
        ),
    }
    # 追加第 5 节固定压力测试工况（与 stress_f1_rt_overload 同条件，保留回零段以完整评估负载与停稳）
    stress_profiles = (
        ("stress_combined", "combined", "组合压力：leg 0.58 + lumbar 0.75 + ank +0.05 rad + IMU +3.5°"),
        ("stress_hard_contact", "hard_contact", "硬接触压力：leg 0.60 + lumbar 0.75 + ank +0.04 rad + mu 1.1 + 10 ms"),
        ("stress_leg056_ank050", "leg056_ank+050", "联合边界回归：leg 0.56 + lumbar 0.75 + ank +0.05 rad + IMU +3.5°"),
        ("stress_no_imu_bias", "no_imu_bias", "无偏置组合压力：leg 0.58 + lumbar 0.75 + ank +0.05 rad + IMU 0°"),
        ("stress_pitch_pair", "pitch_pair_only", "仅双髋 Pitch 0.58 对照 + lumbar 0.75 + ank +0.05 rad"),
    )
    for sc_name, prof_name, desc in stress_profiles:
        catalog[sc_name] = ScenarioSpec(
            name=sc_name,
            kind="stress",
            profile=prof_name,
            segments=(
                Segment("wait", 5.0, (0.0, 0.0, 0.0)),
                Segment("forward", 5.0, (0.60, 0.0, 0.0)),
                Segment("settle", 5.0, (0.0, 0.0, 0.0)),
            ),
            description=desc,
        )
    return catalog


SUITES: dict[str, tuple[str, ...]] = {
    # 快速冒烟/初筛：覆盖核心 10 s 站立、起停回零、60 s 长走、10 次起停 + 2 项主压力
    "quick": (
        "zero_wait_10s",
        "rt_start_stop",
        "cruise_60s",
        "stop_go_10x",
        "stress_combined",
        "stress_hard_contact",
    ),
    # 完整第 5 节标准验收套件
    "standard": (
        "zero_wait_10s",
        "zero_wait_10s_bias3p5",
        "rt_start_stop",
        "rt_start_stop_bias3p5",
        "cruise_60s",
        "stop_go_10x",
        "fast_0p80_20s",
        "fast_1p00_20s",
        "omni_back",
        "omni_side_left",
        "omni_side_right",
        "omni_yaw_left",
        "omni_yaw_right",
        "stress_combined",
        "stress_hard_contact",
        "stress_leg056_ank050",
        "stress_no_imu_bias",
        "stress_pitch_pair",
    ),
    # 仅压力矩阵
    "stress": (
        "stress_combined",
        "stress_hard_contact",
        "stress_leg056_ank050",
        "stress_no_imu_bias",
        "stress_pitch_pair",
    ),
}


class ParallelAnkleTransmission:
    """基于 `ankle_f1.yaml` 精确闭链几何的并联脚踝单电机映射与奇异监测器。

    由虚功原理：d(theta_m) = J_m(q) * d(q)，故关节空间力矩与电机力矩满足：
        tau_joint = J_m^T @ tau_motor  =>  tau_motor = (J_m^T)^(-1) @ tau_joint
    其中 q = [q_pitch, q_roll]，theta_m = [theta_motor0, theta_motor1]。
    """

    def __init__(self, ankle_yaml: Path) -> None:
        cfg = yaml.safe_load(ankle_yaml.read_text(encoding="utf-8"))
        origin = np.array(cfg["table"]["motor_origin_rad"], dtype=np.float64)
        step = float(cfg["table"]["motor_step_rad"])
        rows, cols = int(cfg["table"]["rows"]), int(cfg["table"]["columns"])
        self.m_min = origin
        self.m_max = origin + np.array([rows - 1, cols - 1], dtype=np.float64) * step
        self.right_geom = cfg["right_geometry"]

    def _ik_angles_and_limits(
        self, q_pitch: float, q_roll: float, is_left: bool
    ) -> tuple[np.ndarray | None, float, float]:
        """计算两并联电机转角 [rad]、最大曲柄奇异度 |arg| 与最小 FK 查表余量 [rad]。"""
        # 左脚踝与右脚踝在 FK 查表中严格镜像：left_q = (q_pitch, -q_roll)
        q5 = q_pitch
        q6 = -q_roll if is_left else q_roll
        c5, s5 = math.cos(q5), math.sin(q5)
        c6, s6 = math.cos(q6), math.sin(q6)
        max_arg = 0.0
        min_margin = 9.0
        angles = np.zeros(2, dtype=np.float64)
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
                return None, max_arg, -1.0
            theta = math.atan2(a, c) + float(br["assembly_sign"]) * math.acos(arg)
            ang = ((theta - float(br["zero_angle"])) / float(br["motor_direction"]) + math.pi) % (
                2.0 * math.pi
            ) - math.pi
            angles[k] = ang
            min_margin = min(min_margin, ang - self.m_min[k], self.m_max[k] - ang)
        return angles, max_arg, min_margin

    def eval_and_map_torque(
        self,
        q_pitch: float,
        q_roll: float,
        tau_pitch: float,
        tau_roll: float,
        is_left: bool,
    ) -> tuple[float, float, np.ndarray]:
        """返回 (max_abs_arg, min_fk_margin_rad, motor_torques[2] Nm)。"""
        base_ang, max_arg, min_margin = self._ik_angles_and_limits(q_pitch, q_roll, is_left)
        if base_ang is None or max_arg >= 0.999:
            return max_arg, min_margin, np.array([math.nan, math.nan], dtype=np.float64)

        eps = 1e-4
        ap, _, _ = self._ik_angles_and_limits(q_pitch + eps, q_roll, is_left)
        am, _, _ = self._ik_angles_and_limits(q_pitch - eps, q_roll, is_left)
        bp, _, _ = self._ik_angles_and_limits(q_pitch, q_roll + eps, is_left)
        bm, _, _ = self._ik_angles_and_limits(q_pitch, q_roll - eps, is_left)
        if ap is None or am is None or bp is None or bm is None:
            return max_arg, min_margin, np.array([math.nan, math.nan], dtype=np.float64)

        def _wrap_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return (a - b + math.pi) % (2.0 * math.pi) - math.pi

        jac = np.column_stack([_wrap_diff(ap, am) / (2.0 * eps), _wrap_diff(bp, bm) / (2.0 * eps)])
        det = float(jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0])
        if abs(det) < 1e-6:
            return max_arg, min_margin, np.array([math.nan, math.nan], dtype=np.float64)
        tau_q = np.array([tau_pitch, tau_roll], dtype=np.float64)
        # tau_m = (J^T)^(-1) @ tau_q
        tau_m = np.linalg.solve(jac.T, tau_q)
        return max_arg, min_margin, tau_m


def resolve_model_asset(spec: str, export_cache_dir: Path) -> tuple[str, Path, Path]:
    """解析模型输入：支持内置版本名（4.2/4.3/4.4/4.41s）、导出目录或 actor.pt 文件。"""
    p = Path(spec)
    if p.is_file() and p.suffix == ".pt":
        # 对 actor.pt 自动导出到缓存目录，确保 ONNX + params.yaml 完整一致
        tag = f"{p.parent.name}_{p.stem}"
        out_dir = export_cache_dir / tag
        onnx_path = out_dir / "super_29.onnx"
        params_path = out_dir / "params.yaml"
        if not (onnx_path.is_file() and params_path.is_file()):
            out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [sys.executable, str(TOOLS_DIR / "export_f1_super29.py"), "--actor", str(p), "--out", str(out_dir)],
                check=True,
            )
        return tag, onnx_path.resolve(), params_path.resolve()
    if p.is_dir():
        if (p / "super_29.onnx").is_file() and (p / "params.yaml").is_file():
            return p.name, (p / "super_29.onnx").resolve(), (p / "params.yaml").resolve()
        if (p / "super_29" / "super_29.onnx").is_file():
            sub = p / "super_29"
            return p.name, (sub / "super_29.onnx").resolve(), (sub / "params.yaml").resolve()
        if (p / "actor.pt").is_file():
            return resolve_model_asset(str(p / "actor.pt"), export_cache_dir)
        raise FileNotFoundError(f"目录 {p} 下未找到 super_29.onnx/params.yaml 或 actor.pt")

    # 快捷别名：允许直接传 4.41s 等已归档实验版本
    alias_dirs = {
        "4.41s": REPO / "czy/sm_exp/artifacts/exp_sm_f1_4.41s/deploy_super_29",
        "4.4s": REPO / "czy/sm_exp/artifacts/exp_sm_f1_4.4s/deploy_super_29",
    }
    if spec in alias_dirs and (alias_dirs[spec] / "super_29.onnx").is_file():
        d = alias_dirs[spec]
        return spec, (d / "super_29.onnx").resolve(), (d / "params.yaml").resolve()

    rl_cfg = yaml.safe_load(sim.RL_X1_YAML.read_text(encoding="utf-8"))
    return sim.resolve_super29_policy(rl_cfg, spec)


def _quat_to_yaw(q: np.ndarray) -> float:
    """wxyz 四元数转航向角 yaw [rad]。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _unwrap_angle_diff(cur: float, ref: float) -> float:
    return (cur - ref + math.pi) % (2.0 * math.pi) - math.pi


def run_single_evaluation(task: tuple[str, str, str, str, int, int, str, bool]) -> dict:
    """运行单个 (model, scenario, seed) 的 1 kHz 闭环验收并返回完整结构化指标。"""
    model_name, onnx_str, params_str, scenario_name, seed, policy_delay_ms, out_str, record_video = task
    onnx_path = Path(onnx_str)
    params_path = Path(params_str)
    out_dir = Path(out_str)
    catalog = build_scenario_catalog()
    sc = catalog[scenario_name]
    prof = ALL_PROFILES[sc.profile]

    model, joint_names = sim.build_f1_torque_model(DEFAULT_XML, timestep=0.001)
    prof.apply(model, joint_names)
    data = mujoco.MjData(model)
    foot_parts = collect_foot_meshes(model)

    rl_cfg = yaml.safe_load(sim.RL_X1_YAML.read_text(encoding="utf-8"))
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    assert [j["name"] for j in params["joints"]] == joint_names, "关节顺序与 params.yaml 不一致"

    q0 = np.array([j["q0"] for j in params["joints"]], dtype=np.float64)
    action_scale = np.array([j["action_scale"] for j in params["joints"]], dtype=np.float64)
    kp_s29 = np.array([j["kp"] for j in params["joints"]], dtype=np.float64)
    kd_s29 = np.array([j["kd"] for j in params["joints"]], dtype=np.float64)
    effort_lim = np.array([j["effort_limit"] for j in params["joints"]], dtype=np.float64)
    lower = np.array([j["min_position"] for j in params["joints"]], dtype=np.float64)
    upper = np.array([j["max_position"] for j in params["joints"]], dtype=np.float64)

    # 关键关节分组索引
    j_idx = {n: i for i, n in enumerate(joint_names)}
    la_p, la_r = j_idx["left_ankle_pitch_joint"], j_idx["left_ankle_roll_joint"]
    ra_p, ra_r = j_idx["right_ankle_pitch_joint"], j_idx["right_ankle_roll_joint"]
    ankle_set = {la_p, la_r, ra_p, ra_r}
    leg8_idx = np.array([i for i, n in enumerate(joint_names) if "_hip_" in n or "_knee_" in n], dtype=np.int64)
    leg8_names = [joint_names[i] for i in leg8_idx]
    lumbar_idx = np.array(
        [j_idx["lumbar_yaw_joint"], j_idx["lumbar_roll_joint"], j_idx["lumbar_pitch_joint"]],
        dtype=np.int64,
    )
    other_idx = np.array(
        [i for i in range(29) if i not in set(leg8_idx.tolist()) and i not in set(lumbar_idx.tolist()) and i not in ankle_set],
        dtype=np.int64,
    )
    l_knee_idx, r_knee_idx = j_idx["left_knee_pitch_joint"], j_idx["right_knee_pitch_joint"]

    # 读取腰部解耦防抖保护参数
    lguard_cfg = rl_cfg["controllers"]["super_29"].get("lumbar_guard_conf", {})
    l_roll_lim = lguard_cfg.get("roll_limit", [-0.31, 0.295])
    l_pitch_lim = lguard_cfg.get("pitch_limit", [-0.22, 0.75])
    l_debounce_ticks = max(1, int(round(float(lguard_cfg.get("debounce_ms", 50.0)))))
    l_return_vel = float(lguard_cfg.get("return_vel_rad_s", 0.10))

    stand_q, stand_kp, stand_kd = sim.load_pd_stand_profile(rl_cfg, joint_names)

    ort_opts = ort.SessionOptions()
    ort_opts.intra_op_num_threads = 1
    ort_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), ort_opts, providers=["CPUExecutionProvider"])

    place_on_floor(model, data, foot_parts, stand_q, z_guess=0.60)
    mujoco.mj_forward(model, data)

    # 提取左右足底几何（用于精确脚尖/脚跟高度与接触检测）
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    left_foot_gids: set[int] = set()
    right_foot_gids: set[int] = set()
    for gid, _ in foot_parts:
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gname.startswith("left_"):
            left_foot_gids.add(gid)
        elif gname.startswith("right_"):
            right_foot_gids.add(gid)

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
    torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lumbar_pitch_link")
    track_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    def _foot_kinematics(sole_geom: tuple[int, np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, float, float, float, np.ndarray]:
        """返回 (脚底最低 z mm, 脚尖 z mm, 脚跟 z mm, 趾跟差 mm, 脚尖世界坐标 m)。"""
        gid, sole_local, toe_local, heel_local = sole_geom
        R = data.geom_xmat[gid].reshape(3, 3)
        p = data.geom_xpos[gid]
        rz_vec = R[2, :]
        pz = float(p[2])
        min_z_mm = float((sole_local @ rz_vec).min() + pz) * 1000.0
        toe_w = R @ toe_local + p
        heel_z_mm = float(heel_local @ rz_vec + pz) * 1000.0
        toe_z_mm = float(toe_w[2]) * 1000.0
        return min_z_mm, toe_z_mm, heel_z_mm, toe_z_mm - heel_z_mm, toe_w

    def _foot_ground_contacts() -> tuple[bool, bool]:
        """实时检查 MuJoCo 接触列表，返回 (左脚触地, 右脚触地)。"""
        lc = False
        rc = False
        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == floor_gid:
                other = g2
            elif g2 == floor_gid:
                other = g1
            else:
                continue
            if other in left_foot_gids:
                lc = True
            elif other in right_foot_gids:
                rc = True
        return lc, rc

    # 传感器与控制器对象
    acc_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_accel")])
    gyro_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_gyro")])
    quat_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "chest_quat")])

    gravity_filter = sim.Super29GravityFilterPy(kp=1.0, accel_sigma=0.8, gravity_norm=9.81)
    ankle_guard = sim.Super29AnkleGuardPy(enabled=True, wall_kp=300.0, wall_kd=12.0)
    ankle_trans = ParallelAnkleTransmission(sim.ANKLE_YAML)
    rng = np.random.default_rng(seed)

    pre_stand_s = 1.5
    rt_press_tick = int(round(pre_stand_s * 1000))
    seg_bounds: list[tuple[int, int, Segment]] = []
    cur_t = 0
    for seg in sc.segments:
        dur = int(round(seg.duration_s * 1000))
        seg_bounds.append((cur_t, cur_t + dur, seg))
        cur_t += dur
    rt_total_ticks = cur_t
    total_ticks = rt_press_tick + rt_total_ticks

    # 预分配 1 kHz 紧凑数组，便于精准统计所有负载、接触与姿态
    leg8_demand = np.zeros((rt_total_ticks, 8), dtype=np.float32)
    leg8_applied = np.zeros((rt_total_ticks, 8), dtype=np.float32)
    ankle_motor_demand = np.zeros((rt_total_ticks, 4), dtype=np.float32)
    ankle_motor_applied = np.zeros((rt_total_ticks, 4), dtype=np.float32)
    lumbar_demand = np.zeros((rt_total_ticks, 3), dtype=np.float32)
    other_demand = np.zeros((rt_total_ticks, len(other_idx)), dtype=np.float32)
    seg_id_arr = np.zeros(rt_total_ticks, dtype=np.int16)
    cmd_vx_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    cmd_vy_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    cmd_wz_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    act_vx_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    act_vy_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    act_wz_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    pelvis_tilt_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    torso_pitch_true_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    torso_pitch_filt_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    torso_roll_true_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    lumbar_pitch_deg_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    lumbar_roll_rad_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    pelvis_xy_arr = np.zeros((rt_total_ticks, 2), dtype=np.float32)
    pelvis_yaw_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    pelvis_z_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    com_x_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    l_contact_arr = np.zeros(rt_total_ticks, dtype=np.bool_)
    r_contact_arr = np.zeros(rt_total_ticks, dtype=np.bool_)
    l_toe_z_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    r_toe_z_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    l_heel_z_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    r_heel_z_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    l_toe_minus_heel_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    r_toe_minus_heel_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    l_sole_min_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    r_sole_min_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    l_toe_speed_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    r_toe_speed_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    ankle_rel_mm_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    l_knee_arr = np.zeros(rt_total_ticks, dtype=np.float32)
    r_knee_arr = np.zeros(rt_total_ticks, dtype=np.float32)

    R_imu_pitch_bias = sim.rot_y(math.radians(prof.pitch_bias_deg))

    # 策略运行状态
    hist_ring: np.ndarray | None = None
    last_action = np.zeros(29, dtype=np.float32)
    target_s29 = q0.copy()
    pending_target: np.ndarray | None = None
    cmd_slewed = np.zeros(3, dtype=np.float64)
    cmd_slew_rate = np.array([float(sc.cmd_slew_x), 0.30, 0.50], dtype=np.float64)

    mode = "pd_stand"
    handover_steps = 200
    handover_tick = 0
    s29_tick = 0
    s29_started = False
    prev_cmd_q = stand_q.copy()
    prev_cmd_kp = stand_kp.copy()
    prev_cmd_kd = stand_kd.copy()

    pre_fall = False
    fault: str | None = None
    fault_time_s: float | None = None
    fell = False
    fall_time_s: float | None = None
    lumbar_limit_ticks = 0
    wall_active_ticks = 0
    worst_ankle_arg = 0.0
    min_ankle_margin = 9.0

    prev_l_toe_w: np.ndarray | None = None
    prev_r_toe_w: np.ndarray | None = None

    # 可选视频渲染
    renderer = None
    frames: list[np.ndarray] = []
    if record_video:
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

    def pack_obs(ring: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        terms = np.split(ring, [3, 6, 35, 64], axis=1)
        flat = np.concatenate([t.ravel() for t in terms] + [cmd.astype(np.float32)])
        return flat[None, :]

    seg_cursor = 0
    for tick in range(total_ticks):
        t_s = tick * 0.001
        q = data.qpos[7:36].copy()
        dq = data.qvel[6:35].copy()

        gyro_true = data.sensordata[gyro_adr : gyro_adr + 3].copy()
        accel_true = data.sensordata[acc_adr : acc_adr + 3].copy()
        quat_true = data.sensordata[quat_adr : quat_adr + 4].copy()

        gyro_meas = gyro_true + rng.normal(0.0, 0.004, size=3)
        accel_meas = accel_true + rng.normal(0.0, 0.06, size=3)
        if prof.pitch_bias_deg != 0.0:
            accel_meas = R_imu_pitch_bias.T @ accel_meas
        g_torso_filter = gravity_filter.update(gyro_meas, accel_meas, 0.001)

        if tick == rt_press_tick:
            mode = "super_29"
            handover_tick = 0
            s29_tick = 0
            s29_started = False
            hist_ring = None
            last_action.fill(0.0)
            cmd_slewed.fill(0.0)
            lumbar_limit_ticks = 0
            prev_cmd_q = stand_q.copy()
            prev_cmd_kp = stand_kp.copy()
            prev_cmd_kd = stand_kd.copy()

        rt_idx = tick - rt_press_tick
        req_cmd = np.zeros(3, dtype=np.float64)
        if rt_idx >= 0:
            while seg_cursor + 1 < len(seg_bounds) and rt_idx >= seg_bounds[seg_cursor][1]:
                seg_cursor += 1
            req_cmd = np.array(seg_bounds[seg_cursor][2].cmd, dtype=np.float64)

        if mode == "pd_stand":
            tau_raw = stand_kp * (stand_q - q) - stand_kd * dq
        else:
            qy, qr, qp = q[lumbar_idx[0]], q[lumbar_idx[1]], q[lumbar_idx[2]]
            dqy, dqr, dqp = dq[lumbar_idx[0]], dq[lumbar_idx[1]], dq[lumbar_idx[2]]
            R_yaw = sim.rot_z(qy)
            R_yr = R_yaw @ sim.rot_x(-qr)
            R_t2p = R_yr @ sim.rot_y(qp)
            w_rel = (
                np.array([0.0, 0.0, dqy])
                + R_yaw @ np.array([-dqr, 0.0, 0.0])
                + R_yr @ np.array([0.0, dqp, 0.0])
            )
            g_pelvis = R_t2p @ g_torso_filter
            w_pelvis = R_t2p @ gyro_meas - w_rel

            # 硬件安全保护（与部署 C++ 一致）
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
                req = req_cmd.copy() if handover_tick >= handover_steps else np.zeros(3, dtype=np.float64)
                req = np.clip(req, [-0.40, -0.40, -1.00], [sc.forward_limit, 0.40, 1.00])
                max_step = cmd_slew_rate / 50.0
                cmd_slewed = cmd_slewed + np.clip(req - cmd_slewed, -max_step, max_step)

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
                tgt[la_p], tgt[la_r] = ankle_guard.clamp_target(tgt[la_p], tgt[la_r])
                tgt[ra_p], tgt[ra_r] = ankle_guard.clamp_target(tgt[ra_p], tgt[ra_r])
                pending_target = tgt

            if fault is None and pending_target is not None and s29_tick == policy_delay_ms:
                target_s29 = pending_target
                pending_target = None
                s29_started = True
            s29_tick = (s29_tick + 1) % 20

            # 1 kHz 力矩合成（记录未限幅原始 PD 需求）
            if fault is not None:
                tau_raw = np.zeros(29, dtype=np.float64) if fault.startswith("ZERO_EFFORT") else (-kd_s29 * dq)
            elif not s29_started:
                tau_raw = prev_cmd_kp * (prev_cmd_q - q) - prev_cmd_kd * dq
            else:
                blend = 1.0
                if handover_tick < handover_steps:
                    handover_tick += 1
                    blend = handover_tick / float(handover_steps)

                extra_tau = np.zeros(29, dtype=np.float64)
                lp_t, lr_t = ankle_guard.soft_wall_torque(q[la_p], dq[la_p], q[la_r], dq[la_r])
                rp_t, rr_t = ankle_guard.soft_wall_torque(q[ra_p], dq[ra_p], q[ra_r], dq[ra_r])
                extra_tau[la_p] += lp_t
                extra_tau[la_r] += lr_t
                extra_tau[ra_p] += rp_t
                extra_tau[ra_r] += rr_t
                if abs(lp_t) + abs(lr_t) + abs(rp_t) + abs(rr_t) > 1e-6:
                    wall_active_ticks += 1

                tau_raw = np.zeros(29, dtype=np.float64)
                for i in range(29):
                    if i in ankle_set:
                        t_new = kp_s29[i] * (target_s29[i] - q[i]) - kd_s29[i] * dq[i] + extra_tau[i]
                        t_prev = prev_cmd_kp[i] * (prev_cmd_q[i] - q[i]) - prev_cmd_kd[i] * dq[i]
                        tau_raw[i] = (1.0 - blend) * t_prev + blend * t_new
                    else:
                        q_cmd = (1.0 - blend) * prev_cmd_q[i] + blend * target_s29[i]
                        kp_cmd = (1.0 - blend) * prev_cmd_kp[i] + blend * kp_s29[i]
                        kd_cmd = (1.0 - blend) * prev_cmd_kd[i] + blend * kd_s29[i]
                        tau_raw[i] = kp_cmd * (q_cmd - q[i]) - kd_cmd * dq[i]

        # 并联脚踝 FK 奇异/查表监测与单电机需求映射
        l_arg, l_margin, l_mot_dem = ankle_trans.eval_and_map_torque(
            q[la_p], q[la_r], tau_raw[la_p], tau_raw[la_r], is_left=True
        )
        r_arg, r_margin, r_mot_dem = ankle_trans.eval_and_map_torque(
            q[ra_p], q[ra_r], tau_raw[ra_p], tau_raw[ra_r], is_left=False
        )
        cur_arg = max(l_arg, r_arg)
        cur_margin = min(l_margin, r_margin)
        if rt_idx >= 0:
            worst_ankle_arg = max(worst_ankle_arg, cur_arg)
            min_ankle_margin = min(min_ankle_margin, cur_margin)
            if fault is None and (cur_arg >= 0.999 or cur_margin < 0.0):
                fault = "ZERO_EFFORT(ankle_fk_oob)"
                fault_time_s = t_s
                tau_raw = np.zeros(29, dtype=np.float64)

        data.ctrl[:] = np.clip(tau_raw, -effort_lim, effort_lim)
        mujoco.mj_step(model, data)

        # 读取实际广义力并映射并联脚踝实际单电机力矩
        qfrc_act = data.qfrc_actuator[6:35]
        _, _, l_mot_act = ankle_trans.eval_and_map_torque(
            q[la_p], q[la_r], float(qfrc_act[la_p]), float(qfrc_act[la_r]), is_left=True
        )
        _, _, r_mot_act = ankle_trans.eval_and_map_torque(
            q[ra_p], q[ra_r], float(qfrc_act[ra_p]), float(qfrc_act[ra_r]), is_left=False
        )

        # 姿态与跌倒监测
        R_pelvis = quat_mat(data.qpos[3:7])
        gz_true = max(-1.0, min(1.0, float(R_pelvis[2, 2])))
        pelvis_tilt_deg = math.degrees(math.acos(gz_true))
        pelvis_z = float(data.qpos[2])

        if rt_idx < 0:
            if pelvis_tilt_deg > 55.0 or pelvis_z < 0.35:
                pre_fall = True
            # 维护上一帧足尖坐标供 RT 首帧差分
            _, _, _, _, prev_l_toe_w = _foot_kinematics(left_sole_geom)
            _, _, _, _, prev_r_toe_w = _foot_kinematics(right_sole_geom)
            continue

        if not fell and (pelvis_tilt_deg > 55.0 or pelvis_z < 0.35):
            fell = True
            fall_time_s = t_s

        # 1 kHz 状态采集
        v_pelvis = R_pelvis.T @ data.qvel[0:3]
        R_torso_true = quat_mat(quat_true)
        g_torso_true = R_torso_true.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        tp_true, tr_true = sim.gravity_to_pitch_roll_deg(g_torso_true)
        tp_filt, _ = sim.gravity_to_pitch_roll_deg(g_torso_filter)

        l_min_mm, l_toe_mm, l_heel_mm, l_tmh, l_toe_w = _foot_kinematics(left_sole_geom)
        r_min_mm, r_toe_mm, r_heel_mm, r_tmh, r_toe_w = _foot_kinematics(right_sole_geom)
        l_spd = float(np.linalg.norm((l_toe_w[:2] - prev_l_toe_w[:2]) * 1000.0)) if prev_l_toe_w is not None else 0.0
        r_spd = float(np.linalg.norm((r_toe_w[:2] - prev_r_toe_w[:2]) * 1000.0)) if prev_r_toe_w is not None else 0.0
        prev_l_toe_w, prev_r_toe_w = l_toe_w, r_toe_w
        lc, rc = _foot_ground_contacts()

        seg_id_arr[rt_idx] = seg_cursor
        cmd_vx_arr[rt_idx] = cmd_slewed[0]
        cmd_vy_arr[rt_idx] = cmd_slewed[1]
        cmd_wz_arr[rt_idx] = cmd_slewed[2]
        act_vx_arr[rt_idx] = v_pelvis[0]
        act_vy_arr[rt_idx] = v_pelvis[1]
        act_wz_arr[rt_idx] = data.qvel[5]
        pelvis_tilt_arr[rt_idx] = pelvis_tilt_deg
        torso_pitch_true_arr[rt_idx] = tp_true
        torso_pitch_filt_arr[rt_idx] = tp_filt
        torso_roll_true_arr[rt_idx] = tr_true
        lumbar_pitch_deg_arr[rt_idx] = math.degrees(float(q[lumbar_idx[2]]))
        lumbar_roll_rad_arr[rt_idx] = float(q[lumbar_idx[1]])
        pelvis_xy_arr[rt_idx] = data.qpos[0:2]
        pelvis_yaw_arr[rt_idx] = _quat_to_yaw(data.qpos[3:7])
        pelvis_z_arr[rt_idx] = pelvis_z
        com_x_arr[rt_idx] = float(data.subtree_com[1, 0])
        l_contact_arr[rt_idx] = lc
        r_contact_arr[rt_idx] = rc
        l_toe_z_mm_arr[rt_idx] = l_toe_mm
        r_toe_z_mm_arr[rt_idx] = r_toe_mm
        l_heel_z_mm_arr[rt_idx] = l_heel_mm
        r_heel_z_mm_arr[rt_idx] = r_heel_mm
        l_toe_minus_heel_arr[rt_idx] = l_tmh
        r_toe_minus_heel_arr[rt_idx] = r_tmh
        l_sole_min_mm_arr[rt_idx] = l_min_mm
        r_sole_min_mm_arr[rt_idx] = r_min_mm
        l_toe_speed_arr[rt_idx] = l_spd
        r_toe_speed_arr[rt_idx] = r_spd
        ankle_rel_mm_arr[rt_idx] = abs(
            float(data.xpos[l_ankle_body_id][2]) - float(data.xpos[r_ankle_body_id][2])
        ) * 1000.0
        l_knee_arr[rt_idx] = q[l_knee_idx]
        r_knee_arr[rt_idx] = q[r_knee_idx]

        leg8_demand[rt_idx] = tau_raw[leg8_idx]
        leg8_applied[rt_idx] = qfrc_act[leg8_idx]
        ankle_motor_demand[rt_idx] = [l_mot_dem[0], l_mot_dem[1], r_mot_dem[0], r_mot_dem[1]]
        ankle_motor_applied[rt_idx] = [l_mot_act[0], l_mot_act[1], r_mot_act[0], r_mot_act[1]]
        lumbar_demand[rt_idx] = tau_raw[lumbar_idx]
        other_demand[rt_idx] = tau_raw[other_idx]

        if renderer is not None and (rt_idx % 20 == 0):
            cam.lookat[:] = [float(data.xpos[track_body_id][0]), float(data.xpos[track_body_id][1]), 0.62]
            renderer.update_scene(data, camera=cam, scene_option=scene_opt)
            frame = renderer.render()
            seg_lbl = sc.segments[seg_cursor].label
            hud = [
                f"{model_name} | {sc.name} (seed={seed}) | {seg_lbl}",
                f"t={rt_idx/1000.0:5.2f}s  cmd=({cmd_slewed[0]:+.2f},{cmd_slewed[1]:+.2f},{cmd_slewed[2]:+.2f})  act_vx={v_pelvis[0]:+.2f}",
                f"pelvTilt={pelvis_tilt_deg:4.1f}deg  torsoP={tp_true:+4.1f}deg  lumbP={math.degrees(q[lumbar_idx[2]]):+4.1f}deg",
                f"legMax={float(np.abs(tau_raw[leg8_idx]).max()):5.1f}Nm  ankMotMax={float(np.nanmax(np.abs(ankle_motor_demand[rt_idx]))):4.1f}Nm",
            ]
            frames.append(sim.draw_hud(frame, hud, (255, 100, 100) if (fault or fell) else (110, 235, 165)))

    if renderer is not None:
        renderer.close()
        vdir = out_dir / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(vdir / f"{model_name}_{sc.name}_s{seed}.mp4", frames, fps=50, quality=7)

    # 有效时长截断（绝不将跌倒或保护后的零力矩混入统计）
    stop_candidates = [rt_total_ticks]
    if fault_time_s is not None:
        stop_candidates.append(max(0, int(round((fault_time_s - pre_stand_s) * 1000))))
    if fall_time_s is not None:
        stop_candidates.append(max(0, int(round((fall_time_s - pre_stand_s) * 1000))))
    valid_ms = min(stop_candidates)
    completed = (not pre_fall) and (not fell) and (fault is None) and (valid_ms == rt_total_ticks)
    vslice = slice(0, valid_ms)

    # === 1. 全执行器 1 kHz 负载汇总 ===
    row: dict = {
        "model": model_name,
        "scenario": sc.name,
        "kind": sc.kind,
        "profile": sc.profile,
        "seed": seed,
        "pre_fall": pre_fall,
        "completed": completed,
        "fell": fell,
        "fault": fault or "",
        "valid_ms": valid_ms,
        "total_ms": rt_total_ticks,
        "max_pelvis_tilt_deg": round(float(pelvis_tilt_arr[vslice].max()), 2) if valid_ms else None,
        "max_torso_pitch_true_deg": round(float(np.abs(torso_pitch_true_arr[vslice]).max()), 2) if valid_ms else None,
        "max_torso_pitch_filt_deg": round(float(np.abs(torso_pitch_filt_arr[vslice]).max()), 2) if valid_ms else None,
        "max_lumbar_pitch_deg": round(float(np.abs(lumbar_pitch_deg_arr[vslice]).max()), 2) if valid_ms else None,
        "max_lumbar_roll_rad": round(float(np.abs(lumbar_roll_rad_arr[vslice]).max()), 4) if valid_ms else None,
        "min_z_m": round(float(pelvis_z_arr[vslice].min()), 3) if valid_ms else None,
        "worst_ankle_arg": round(float(worst_ankle_arg), 4),
        "min_ankle_fk_margin_rad": round(float(min_ankle_margin), 4),
        "ankle_wall_active_ms": int(wall_active_ticks),
    }

    if valid_ms > 0:
        ld = np.abs(leg8_demand[vslice])
        la = np.abs(leg8_applied[vslice])
        leg_limits = effort_lim[leg8_idx].astype(np.float32)
        ti, ji = np.unravel_index(int(ld.argmax()), ld.shape)
        row.update(
            leg8_demand_max_nm=round(float(ld[ti, ji]), 2),
            leg8_demand_p95_nm=round(float(np.quantile(ld.max(axis=1), 0.95)), 2),
            leg8_peak_joint=leg8_names[ji],
            leg8_peak_time_s=round(ti / 1000.0, 3),
            leg8_gt100_ms=int(np.any(ld > 100.0, axis=1).sum()),
            leg8_gt_limit_ms=int(np.any(ld > leg_limits[None, :], axis=1).sum()),
            leg8_applied_max_nm=round(float(la.max()), 2),
            leg8_applied_p95_nm=round(float(np.quantile(la.max(axis=1), 0.95)), 2),
        )
        # 并联脚踝 4 个单电机（排除奇异 NaN 帧）
        am_d = np.abs(ankle_motor_demand[vslice])
        am_a = np.abs(ankle_motor_applied[vslice])
        finite_m = np.all(np.isfinite(am_d), axis=1)
        if finite_m.any():
            am_d_ok = am_d[finite_m]
            am_a_ok = am_a[finite_m]
            row.update(
                ankle_motor_demand_max_nm=round(float(am_d_ok.max()), 2),
                ankle_motor_demand_p95_nm=round(float(np.quantile(am_d_ok.max(axis=1), 0.95)), 2),
                ankle_motor_applied_max_nm=round(float(am_a_ok.max()), 2),
            )
        # 腰部 3 轴与其他上身执行器单独报告
        lumb_d = np.abs(lumbar_demand[vslice])
        lumb_lim = effort_lim[lumbar_idx].astype(np.float32)
        oth_d = np.abs(other_demand[vslice])
        oth_lim = effort_lim[other_idx].astype(np.float32)
        row.update(
            lumbar_demand_max_nm=round(float(lumb_d.max()), 2),
            lumbar_demand_p95_nm=round(float(np.quantile(lumb_d.max(axis=1), 0.95)), 2),
            lumbar_gt_limit_ms=int(np.any(lumb_d > lumb_lim[None, :], axis=1).sum()),
            other_demand_max_nm=round(float(oth_d.max()), 2),
            other_gt_limit_ms=int(np.any(oth_d > oth_lim[None, :], axis=1).sum()),
        )

        # 基于 MuJoCo 接触 + 足尖切向速度的真实拖地与支撑滑移统计
        l_drag = (l_contact_arr[vslice]) & (l_toe_z_mm_arr[vslice] < 8.0) & (l_toe_speed_arr[vslice] > 0.15)
        r_drag = (r_contact_arr[vslice]) & (r_toe_z_mm_arr[vslice] < 8.0) & (r_toe_speed_arr[vslice] > 0.15)
        # 区分“拖地（前摆/非站立支撑时低足尖高速擦地）”与“支撑滑移”
        moving_mask = (np.abs(cmd_vx_arr[vslice]) > 0.05) | (np.abs(cmd_vy_arr[vslice]) > 0.05) | (np.abs(cmd_wz_arr[vslice]) > 0.05)
        row["toe_drag_contact_ms"] = int(((l_drag | r_drag) & moving_mask).sum())
        sup_speeds = []
        if (l_contact_arr[vslice] & moving_mask).any():
            sup_speeds.append(l_toe_speed_arr[vslice][l_contact_arr[vslice] & moving_mask])
        if (r_contact_arr[vslice] & moving_mask).any():
            sup_speeds.append(r_toe_speed_arr[vslice][r_contact_arr[vslice] & moving_mask])
        row["support_slip_p90_mps"] = (
            round(float(np.quantile(np.concatenate(sup_speeds), 0.90)), 3) if sup_speeds else 0.0
        )
        # 1 kHz 双脚腾空相统计（无接触且左右脚底碰撞网格同时 > 10 mm）
        run_mask = cmd_vx_arr[vslice] >= 0.80
        if run_mask.any():
            both_z = np.minimum(l_sole_min_mm_arr[vslice][run_mask], r_sole_min_mm_arr[vslice][run_mask])
            no_cnt = (~l_contact_arr[vslice][run_mask]) & (~r_contact_arr[vslice][run_mask])
            row["flight_pct"] = round(float((no_cnt & (both_z > 10.0)).mean()) * 100.0, 1)
            row["max_both_sole_mm"] = round(float(both_z.max()), 1)
        else:
            row["flight_pct"] = 0.0
            row["max_both_sole_mm"] = 0.0
        # 达速后稳态跑步窗口统计（剔除加速斜坡：仅取达到目标前向速度 >= 90% 的区段）
        max_cmd_vx = float(cmd_vx_arr[vslice].max()) if valid_ms else 0.0
        steady_mask = cmd_vx_arr[vslice] >= max(1.05, 0.90 * max_cmd_vx)
        if max_cmd_vx >= 1.10 and steady_mask.any():
            sb_z = np.minimum(l_sole_min_mm_arr[vslice][steady_mask], r_sole_min_mm_arr[vslice][steady_mask])
            s_nocnt = (~l_contact_arr[vslice][steady_mask]) & (~r_contact_arr[vslice][steady_mask])
            row["steady_mean_vx_mps"] = round(float(act_vx_arr[vslice][steady_mask].mean()), 3)
            row["steady_flight_pct"] = round(float((s_nocnt & (sb_z > 10.0)).mean()) * 100.0, 1)
            row["steady_max_both_sole_mm"] = round(float(sb_z.max()), 1)
        else:
            row["steady_mean_vx_mps"] = None
            row["steady_flight_pct"] = 0.0
            row["steady_max_both_sole_mm"] = 0.0

    # === 2. 各工况专属第 5 节验收指标与门禁 ===
    gates: dict[str, bool] = {"completed": completed}

    if sc.kind == "zero_wait" and valid_ms >= 1000:
        w10 = slice(0, valid_ms)
        w5 = slice(0, min(5000, valid_ms))
        com_shift_mm = float(np.max(com_x_arr[200:1000]) - com_x_arr[200]) * 1000.0
        # 双脚同时抬跟：左右脚跟均高于脚尖 > 10 mm 且脚跟离地 > 5 mm
        both_heel_lift = (
            (l_heel_z_mm_arr[w10] - l_toe_z_mm_arr[w10] > 10.0)
            & (r_heel_z_mm_arr[w10] - r_toe_z_mm_arr[w10] > 10.0)
            & (l_heel_z_mm_arr[w10] > 5.0)
            & (r_heel_z_mm_arr[w10] > 5.0)
        )
        max_torso_p10 = float(np.max(torso_pitch_true_arr[w10]))
        max_torso_p5 = float(np.max(torso_pitch_true_arr[w5]))
        max_lumb_p10 = float(np.max(lumbar_pitch_deg_arr[w10]))
        max_lumb_p5 = float(np.max(lumbar_pitch_deg_arr[w5]))
        heel_lift_ms = int(both_heel_lift.sum())
        row.update(
            wait10_torso_pitch_max_deg=round(max_torso_p10, 2),
            wait5_torso_pitch_max_deg=round(max_torso_p5, 2),
            wait10_lumbar_pitch_max_deg=round(max_lumb_p10, 2),
            wait5_lumbar_pitch_max_deg=round(max_lumb_p5, 2),
            wait_com_shift_0p2_1p0_mm=round(com_shift_mm, 1),
            wait10_both_heel_lift_ms=heel_lift_ms,
            wait10_max_heel_z_mm=round(float(max(l_heel_z_mm_arr[w10].max(), r_heel_z_mm_arr[w10].max())), 1),
        )
        gates.update(
            wait_torso_le_8deg=(max_torso_p10 <= 8.0),
            wait_lumbar_le_5deg=(max_lumb_p10 <= 5.0),
            wait_com_shift_le_65mm=(com_shift_mm <= 65.0),
            wait_no_both_heel_lift=(heel_lift_ms < 200),
            load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0),
        )

    elif sc.kind in ("rt_start_stop", "stress") and valid_ms > 0:
        # 定位 forward 与 settle 段边界
        fwd_s, fwd_e = seg_bounds[1][0], seg_bounds[1][1]
        set_s, set_e = seg_bounds[2][0], seg_bounds[2][1]
        # 首步响应与首步趾跟差（对齐 replay_f1_rt_deploy_sim 口径）
        if valid_ms > fwd_s:
            fs_end = min(valid_ms, fwd_s + 2000)
            k0_l, k0_r = float(l_knee_arr[fwd_s]), float(r_knee_arr[fwd_s])
            first_step_ms: int | None = None
            for t_i in range(fwd_s, fs_end):
                if (
                    abs(float(l_knee_arr[t_i]) - k0_l) > 0.12
                    or abs(float(r_knee_arr[t_i]) - k0_r) > 0.12
                    or float(ankle_rel_mm_arr[t_i]) > 15.0
                ):
                    first_step_ms = t_i - fwd_s
                    break
            row["first_step_response_s"] = round(first_step_ms / 1000.0, 3) if first_step_ms is not None else None
            if first_step_ms is not None:
                win_a = fwd_s + first_step_ms
                win_b = min(valid_ms, win_a + 600)
                l_pk = float(l_sole_min_mm_arr[win_a:win_b].max())
                r_pk = float(r_sole_min_mm_arr[win_a:win_b].max())
                swing_left = l_pk >= r_pk
                tmh_arr = l_toe_minus_heel_arr[win_a:win_b] if swing_left else r_toe_minus_heel_arr[win_a:win_b]
                toe_arr = l_toe_z_mm_arr[win_a:win_b] if swing_left else r_toe_z_mm_arr[win_a:win_b]
                con_arr = l_contact_arr[win_a:win_b] if swing_left else r_contact_arr[win_a:win_b]
                spd_arr = l_toe_speed_arr[win_a:win_b] if swing_left else r_toe_speed_arr[win_a:win_b]
                row["first_step_min_toe_minus_heel_mm"] = round(float(tmh_arr.min()), 2)
                row["first_step_min_toe_z_mm"] = round(float(toe_arr.min()), 2)
                row["first_step_contact_drag_ms"] = int(((con_arr) & (toe_arr < 8.0) & (spd_arr > 0.15)).sum())
            else:
                row["first_step_min_toe_minus_heel_mm"] = None
                row["first_step_contact_drag_ms"] = None

            # 行走稳态段（forward 启动 1.5 s 后）
            walk_a = min(valid_ms, fwd_s + 1500)
            walk_b = min(valid_ms, fwd_e)
            if walk_b > walk_a:
                mean_vx = float(act_vx_arr[walk_a:walk_b].mean())
                rel_p90 = float(np.quantile(ankle_rel_mm_arr[walk_a:walk_b], 0.90))
                sole_p90 = float(
                    np.quantile(np.maximum(l_sole_min_mm_arr[walk_a:walk_b], r_sole_min_mm_arr[walk_a:walk_b]), 0.90)
                )
                row.update(
                    mean_forward_vx_mps=round(mean_vx, 3),
                    walk_ankle_rel_clearance_p90_mm=round(rel_p90, 2),
                    walk_sole_min_clearance_p90_mm=round(sole_p90, 2),
                )
        # 阶段拆分八髋膝负载（wait / ramp / walk / settle）
        for pname, pmask in (
            ("wait", np.arange(valid_ms) < fwd_s),
            ("ramp", (np.arange(valid_ms) >= fwd_s) & (np.arange(valid_ms) < fwd_e) & (cmd_vx_arr[:valid_ms] < 0.599)),
            ("walk", (np.arange(valid_ms) >= fwd_s) & (np.arange(valid_ms) < fwd_e) & (cmd_vx_arr[:valid_ms] >= 0.599)),
            ("settle", np.arange(valid_ms) >= set_s),
        ):
            ids = np.flatnonzero(pmask)
            if len(ids):
                sub_ld = np.abs(leg8_demand[ids])
                row[f"{pname}_leg8_max_nm"] = round(float(sub_ld.max()), 2)
                row[f"{pname}_leg8_gt100_ms"] = int(np.any(sub_ld > 100.0, axis=1).sum())

        # 回零后 3~10 s 姿态、稳定用时与制动距离
        if valid_ms > set_s + 3000:
            p3_a = set_s + 3000
            p3_b = min(valid_ms, set_e)
            spd_xy = np.hypot(act_vx_arr[p3_a:p3_b], act_vy_arr[p3_a:p3_b])
            set_mean_spd = float(spd_xy.mean())
            set_pelv_tilt = float(pelvis_tilt_arr[p3_a:p3_b].max())
            set_torso_p = float(np.abs(torso_pitch_true_arr[p3_a:p3_b]).max())
            set_lumb_p = float(np.abs(lumbar_pitch_deg_arr[p3_a:p3_b]).max())
            # 制动距离（从进入 settle 到末帧的水平位移）
            brake_dist = float(np.linalg.norm(pelvis_xy_arr[p3_b - 1] - pelvis_xy_arr[set_s]))
            # 稳定用时：进入 settle 后首次连续 0.5 s 满足速度 <= 0.05 且骨盆倾角 <= 6°
            settle_spd_all = np.hypot(act_vx_arr[set_s:p3_b], act_vy_arr[set_s:p3_b])
            ok_mask = (settle_spd_all <= 0.05) & (pelvis_tilt_arr[set_s:p3_b] <= 6.0)
            settle_time_s: float | None = None
            run_len = 0
            for k_i, is_ok in enumerate(ok_mask):
                run_len = run_len + 1 if is_ok else 0
                if run_len >= 500:
                    settle_time_s = (k_i - 499) / 1000.0
                    break
            row.update(
                settle_post3s_mean_speed_mps=round(set_mean_spd, 4),
                settle_post3s_pelvis_tilt_deg=round(set_pelv_tilt, 2),
                settle_post3s_torso_pitch_deg=round(set_torso_p, 2),
                settle_post3s_lumbar_pitch_deg=round(set_lumb_p, 2),
                settle_time_s=round(settle_time_s, 2) if settle_time_s is not None else None,
                brake_distance_m=round(brake_dist, 3),
            )
            if sc.kind == "rt_start_stop":
                gates.update(
                    first_step_lt_0p50s=(row["first_step_response_s"] is not None and row["first_step_response_s"] < 0.50),
                    first_step_no_toe_drag=(
                        row["first_step_min_toe_minus_heel_mm"] is not None
                        and row["first_step_min_toe_minus_heel_mm"] >= -10.0
                    ),
                    walk_vx_ge_0p45=(row.get("mean_forward_vx_mps", 0.0) >= 0.45),
                    walk_clearance_ge_22mm=(row.get("walk_ankle_rel_clearance_p90_mm", 0.0) >= 22.0),
                    settle_speed_le_0p05=(set_mean_spd <= 0.05),
                    settle_pelvis_le_6deg=(set_pelv_tilt <= 6.0),
                    settle_torso_le_8deg=(set_torso_p <= 8.0),
                    settle_lumbar_le_5deg=(set_lumb_p <= 5.0),
                    load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0),
                )
        if sc.kind == "stress":
            gates.update(
                stress_walk_ge_0p45=(row.get("mean_forward_vx_mps", 0.0) >= 0.45),
                load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0),
            )

    elif sc.kind in ("cruise_60s", "fast_walk") and valid_ms > 0:
        fwd_s, fwd_e = seg_bounds[1][0], seg_bounds[1][1]
        walk_a = min(valid_ms, fwd_s + 2000)
        walk_b = min(valid_ms, fwd_e)
        if walk_b > walk_a:
            vx_seg = act_vx_arr[walk_a:walk_b]
            mean_vx = float(vx_seg.mean())
            # 1 s 滑窗检测是否出现中途停顿（均值 < 0.15 m/s）
            win_1s = np.convolve(vx_seg, np.ones(1000, dtype=np.float32) / 1000.0, mode="valid")
            min_1s_vx = float(win_1s.min()) if len(win_1s) else mean_vx
            stalled = min_1s_vx < 0.15
            # 前进距离、横漂与偏航
            dx = float(pelvis_xy_arr[walk_b - 1, 0] - pelvis_xy_arr[fwd_s, 0])
            max_lat_drift = float(np.abs(pelvis_xy_arr[walk_a:walk_b, 1] - pelvis_xy_arr[fwd_s, 1]).max())
            yaw_diffs = np.array([abs(_unwrap_angle_diff(float(y), float(pelvis_yaw_arr[fwd_s]))) for y in pelvis_yaw_arr[walk_a:walk_b:20]])
            max_yaw_deg = math.degrees(float(yaw_diffs.max())) if len(yaw_diffs) else 0.0
            # 左右支撑占比与步频（基于足底触地上升沿）
            lc_w = l_contact_arr[walk_a:walk_b]
            rc_w = r_contact_arr[walk_a:walk_b]
            l_stance_ratio = float(lc_w.mean())
            r_stance_ratio = float(rc_w.mean())
            l_steps = int(np.sum((~lc_w[:-1]) & lc_w[1:]))
            r_steps = int(np.sum((~rc_w[:-1]) & rc_w[1:]))
            dur_w = (walk_b - walk_a) / 1000.0
            cadence_hz = (l_steps + r_steps) / dur_w
            row.update(
                mean_forward_vx_mps=round(mean_vx, 3),
                min_1s_vx_mps=round(min_1s_vx, 3),
                mid_stall=stalled,
                forward_distance_m=round(dx, 2),
                max_lateral_drift_m=round(max_lat_drift, 3),
                max_yaw_drift_deg=round(max_yaw_deg, 2),
                left_stance_ratio=round(l_stance_ratio, 3),
                right_stance_ratio=round(r_stance_ratio, 3),
                stance_asymmetry=round(abs(l_stance_ratio - r_stance_ratio), 3),
                cadence_steps_s=round(cadence_hz, 2),
                torso_roll_std_deg=round(float(torso_roll_true_arr[walk_a:walk_b].std()), 2),
                walk_ankle_rel_clearance_p90_mm=round(float(np.quantile(ankle_rel_mm_arr[walk_a:walk_b], 0.90)), 2),
            )
            if sc.kind == "cruise_60s":
                gates.update(
                    cruise_vx_in_0p54_0p66=(0.54 <= mean_vx <= 0.66),
                    cruise_no_stall=(not stalled),
                    walk_clearance_ge_22mm=(row["walk_ankle_rel_clearance_p90_mm"] >= 22.0),
                    load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0),
                )
            else:
                target_vx = sc.segments[1].cmd[0]
                gates.update(
                    fast_vx_ge_80pct=(mean_vx >= 0.80 * target_vx),
                    fast_no_stall=(not stalled),
                    load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0),
                )

    elif sc.kind == "stop_go_10x" and valid_ms > 0:
        go_ok = 0
        stop_ok = 0
        go_vxs: list[float] = []
        stop_spds: list[float] = []
        for s_start, s_end, seg in seg_bounds:
            if valid_ms < s_end:
                break
            if seg.label.startswith("go_"):
                v_mean = float(act_vx_arr[s_start + 1500 : s_end].mean())
                go_vxs.append(v_mean)
                if v_mean >= 0.35:
                    go_ok += 1
            elif seg.label.startswith("stop_"):
                s_mean = float(np.hypot(act_vx_arr[s_start + 1500 : s_end], act_vy_arr[s_start + 1500 : s_end]).mean())
                stop_spds.append(s_mean)
                if s_mean <= 0.10:
                    stop_ok += 1
        row.update(
            stop_go_go_ok=go_ok,
            stop_go_stop_ok=stop_ok,
            stop_go_mean_go_vx_mps=round(float(np.mean(go_vxs)), 3) if go_vxs else None,
            stop_go_mean_stop_speed_mps=round(float(np.mean(stop_spds)), 3) if stop_spds else None,
        )
        gates.update(
            stop_go_all_10_go=(go_ok == 10),
            stop_go_all_10_stop=(stop_ok == 10),
            load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0),
        )

    elif sc.kind == "omni" and valid_ms > 0:
        mv_s, mv_e = seg_bounds[1][0], seg_bounds[1][1]
        a, b = min(valid_ms, mv_s + 1500), min(valid_ms, mv_e)
        if b > a:
            row.update(
                mean_vx_mps=round(float(act_vx_arr[a:b].mean()), 3),
                mean_vy_mps=round(float(act_vy_arr[a:b].mean()), 3),
                mean_wz_radps=round(float(act_wz_arr[a:b].mean()), 3),
            )
            cmd = sc.segments[1].cmd
            if abs(cmd[0]) > 0.1:
                tracked = (row["mean_vx_mps"] * math.copysign(1.0, cmd[0])) >= 0.5 * abs(cmd[0])
            elif abs(cmd[1]) > 0.1:
                tracked = (row["mean_vy_mps"] * math.copysign(1.0, cmd[1])) >= 0.4 * abs(cmd[1])
            else:
                tracked = (row["mean_wz_radps"] * math.copysign(1.0, cmd[2])) >= 0.5 * abs(cmd[2])
            gates.update(omni_tracked=tracked, load_le_100nm=(row.get("leg8_gt100_ms", 0) == 0))

    failed_gates = [k for k, v in gates.items() if not v]
    row["gates_pass"] = len(failed_gates) == 0
    row["failed_gates"] = "|".join(failed_gates)
    return row


def write_markdown_report(out_dir: Path, rows: list[dict], models: list[str], scenarios: list[str]) -> None:
    """生成可直接查阅或贴入 exp_sm_f1_v2.md 的中文汇总报告。"""
    lines: list[str] = [
        "# exp_sm_f1_4.5 统一离线验收报告",
        "",
        f"- 评估模型：{', '.join(models)}",
        f"- 覆盖工况（{len(scenarios)} 项）：{', '.join(scenarios)}",
        "- 口径说明：1 kHz MuJoCo + 50 Hz ONNX（2 ms 延迟）+ 门控 Mahony 重力滤波 + 1 kHz 并联脚踝软墙与 FK 监测；八髋膝 100 N·m 为仿真复核线（不直接等同真机电气安全结论）。",
        "",
        "## 一、模型总览记分卡",
        "",
        "| 模型 | 通过/总场次 | 标称通过 | 压力通过 | 零速10s上身/腰(°) | 起步首步(s)/趾跟(mm) | 60s均速(m/s)/停顿 | 10次起停(启/停) | 回零3~10s倾角/速 | 标称八髋膝峰值(超100ms) | 压力八髋膝峰值(超100ms) | 并联踝单电机峰值(Nm) |",
        "|---|---:|---:|---:|---|---|---|---|---|---|---|---:|",
    ]
    scorecard_rows: list[dict] = []
    for m in models:
        mr = [r for r in rows if r["model"] == m]
        nom = [r for r in mr if r["kind"] != "stress"]
        str_r = [r for r in mr if r["kind"] == "stress"]
        tot_pass = sum(1 for r in mr if r["gates_pass"])
        nom_pass = sum(1 for r in nom if r["gates_pass"])
        str_pass = sum(1 for r in str_r if r["gates_pass"])

        def _first(sc_name: str) -> dict | None:
            hits = [r for r in mr if r["scenario"] == sc_name]
            return hits[0] if hits else None

        zw = _first("zero_wait_10s")
        rt = _first("rt_start_stop")
        cr = _first("cruise_60s")
        sg = _first("stop_go_10x")

        zw_s = f"{zw.get('wait10_torso_pitch_max_deg','-')} / {zw.get('wait10_lumbar_pitch_max_deg','-')}" if zw else "-"
        rt_s = f"{rt.get('first_step_response_s','-')} / {rt.get('first_step_min_toe_minus_heel_mm','-')}" if rt else "-"
        cr_s = f"{cr.get('mean_forward_vx_mps','-')} / {'停顿' if cr.get('mid_stall') else '无'}" if cr else "-"
        sg_s = f"{sg.get('stop_go_go_ok','-')}/10 · {sg.get('stop_go_stop_ok','-')}/10" if sg else "-"
        set_s = f"{rt.get('settle_post3s_pelvis_tilt_deg','-')}° / {rt.get('settle_post3s_mean_speed_mps','-')}" if rt else "-"

        nom_ok = [r for r in nom if r["completed"] and r.get("leg8_demand_max_nm") is not None]
        str_ok = [r for r in str_r if r["completed"] and r.get("leg8_demand_max_nm") is not None]
        nom_ld = f"{max(r['leg8_demand_max_nm'] for r in nom_ok):.1f} ({sum(r['leg8_gt100_ms'] for r in nom_ok)}ms)" if nom_ok else "-"
        str_ld = f"{max(r['leg8_demand_max_nm'] for r in str_ok):.1f} ({sum(r['leg8_gt100_ms'] for r in str_ok)}ms)" if str_ok else "-"
        ank_vals = [r["ankle_motor_demand_max_nm"] for r in mr if r["completed"] and r.get("ankle_motor_demand_max_nm") is not None]
        ank_pk = f"{max(ank_vals):.1f}" if ank_vals else "-"

        lines.append(
            f"| `{m}` | {tot_pass}/{len(mr)} | {nom_pass}/{len(nom)} | {str_pass}/{len(str_r)} | {zw_s} | {rt_s} | {cr_s} | {sg_s} | {set_s} | {nom_ld} | {str_ld} | {ank_pk} |"
        )
        scorecard_rows.append(
            dict(
                model=m,
                total_pass=tot_pass,
                total_runs=len(mr),
                nominal_pass=nom_pass,
                nominal_runs=len(nom),
                stress_pass=str_pass,
                stress_runs=len(str_r),
                zero_wait_torso_lumbar=zw_s,
                first_step_resp_tmh=rt_s,
                cruise_60s=cr_s,
                stop_go_10x=sg_s,
                settle_post3s=set_s,
                nominal_leg8_peak=nom_ld,
                stress_leg8_peak=str_ld,
                ankle_motor_peak_nm=ank_pk,
            )
        )

    lines.extend(
        [
            "",
            "## 二、逐场明细",
            "",
            "| 模型 | 工况 | seed | 完成 | 门禁 | 均速(m/s) | 骨盆/上身/腰(°) | 八髋膝峰值/P95(Nm) | 超100ms | 踝单电机峰值(Nm) | 拖地接触ms | 失败项 |",
            "|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        vx = r.get("mean_forward_vx_mps", r.get("mean_vx_mps", "-"))
        ang = f"{r.get('max_pelvis_tilt_deg','-')} / {r.get('max_torso_pitch_true_deg','-')} / {r.get('max_lumbar_pitch_deg','-')}"
        ld = f"{r.get('leg8_demand_max_nm','-')} / {r.get('leg8_demand_p95_nm','-')}"
        fail_disp = r["failed_gates"].replace("|", ", ") if r["failed_gates"] else "-"
        lines.append(
            f"| `{r['model']}` | `{r['scenario']}` | {r['seed']} | {'OK' if r['completed'] else ('PRE_FALL' if r['pre_fall'] else 'FAIL')} | {'PASS' if r['gates_pass'] else 'REVIEW'} | {vx} | {ang} | {ld} | {r.get('leg8_gt100_ms','-')} | {r.get('ankle_motor_demand_max_nm','-')} | {r.get('toe_drag_contact_ms','-')} | {fail_disp} |"
        )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out_dir / "model_scorecard.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(scorecard_rows[0]))
        writer.writeheader()
        writer.writerows(scorecard_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="exp_sm_f1_4.5 第 5 节统一离线验收脚本")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="待评模型列表：可为历史版本号(4.2/4.3/4.4/4.41s)、ONNX目录或 actor.pt 文件",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--suite", choices=list(SUITES), default="quick", help="预设工况套件（默认 quick）")
    group.add_argument("--scenarios", nargs="+", choices=list(build_scenario_catalog()), help="自定义点选工况列表")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17], help="随机种子列表（标称与压力统一生效）")
    parser.add_argument(
        "--stress-seeds",
        nargs="+",
        type=int,
        default=None,
        help="可选：单独指定压力测试种子列表（例如 17 42 93 611 733 907）",
    )
    parser.add_argument("--policy-delay-ms", type=int, default=2, help="策略推理通信延迟 [ms]（默认 2 ms）")
    parser.add_argument("--workers", type=int, default=6, help="并行工作进程数（默认 6）")
    parser.add_argument("--record-videos", action="store_true", help="为每场验收保存 50 Hz 带 HUD 审片视频")
    parser.add_argument("--out", type=Path, required=True, help="输出目录（请每次使用独立目录防覆盖）")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    export_cache = args.out / "_exported_models"
    assets = [resolve_model_asset(m, export_cache) for m in args.models]
    if len({n for n, _, _ in assets}) != len(assets):
        parser.error("模型名称重复，请检查 --models 参数")

    catalog = build_scenario_catalog()
    scenarios = list(args.scenarios) if args.scenarios else list(SUITES[args.suite])

    # 写入运行清单（含模型哈希、工况与 MuJoCo 版本，保证可复现）
    manifest = {
        "suite": args.suite if not args.scenarios else "custom",
        "scenarios": {s: asdict(catalog[s]) for s in scenarios},
        "seeds": args.seeds,
        "stress_seeds": args.stress_seeds or args.seeds,
        "policy_delay_ms": args.policy_delay_ms,
        "mujoco_version": mujoco.__version__,
        "models": {
            n: {
                "onnx": str(onnx_p),
                "params": str(params_p),
                "onnx_sha256": hashlib.sha256(onnx_p.read_bytes()).hexdigest(),
                "params_sha256": hashlib.sha256(params_p.read_bytes()).hexdigest(),
            }
            for n, onnx_p, params_p in assets
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tasks: list[tuple[str, str, str, str, int, int, str, bool]] = []
    for name, onnx_p, params_p in assets:
        for sc_name in scenarios:
            sc_seeds = (args.stress_seeds or args.seeds) if catalog[sc_name].kind == "stress" else args.seeds
            for sd in sc_seeds:
                tasks.append(
                    (name, str(onnx_p), str(params_p), sc_name, sd, args.policy_delay_ms, str(args.out), args.record_videos)
                )

    t0 = time.time()
    print(f"[eval45] 启动统一离线验收：{len(assets)} 个模型 × {len(scenarios)} 个工况 = {len(tasks)} 场（workers={args.workers}）", flush=True)
    if args.workers <= 1 or len(tasks) == 1:
        rows = [run_single_evaluation(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            rows = list(pool.map(run_single_evaluation, tasks))

    # 写入全量明细 CSV 与 Markdown 汇总报告
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown_report(args.out, rows, [n for n, _, _ in assets], scenarios)

    elapsed = time.time() - t0
    print(f"[eval45] 验收完成！共耗时 {elapsed:.1f} s，报告 -> {args.out / 'report.md'}", flush=True)
    for name, _, _ in assets:
        mr = [r for r in rows if r["model"] == name]
        passed = sum(1 for r in mr if r["gates_pass"])
        print(f"  - {name:<12}: PASS {passed:2d}/{len(mr):2d} | 失败项={[ (r['scenario'], r['seed'], r['failed_gates']) for r in mr if not r['gates_pass'] ]}")


if __name__ == "__main__":
    main()
