"""6.3b：从 0 训练护机甜点腾空（12%–16%）、低发热（busI2 ≤ 0.28）且 combined 全档 < 98 N·m 的前向慢跑（468D 接口）。

基于 6.1b 与 6.2b 两个实测极端点的精准内插重构：
  - 6.1b（FLIGHT=60/2400, 无防擦地, L=0.80×, 无 bus_heat）：电气极度安全（combined 88.9 N·m / busI2 0.235），
    但 1 kHz 物理有效腾空为 0.00%；
  - 6.2b（FLIGHT=140/5600, clamp 18–22 mm, air_stick 60/3000, L=0.70×, bus_heat=0.6）：1 kHz 物理腾空冲至
    20%–30%（略超护机甜点），标称 busI2 升至 0.37–0.47，且 combined 0.60–0.70 m/s 下 right_knee_pitch 升至
    111–122 N·m（超 100 N·m 1.2–1.6 s）。

6.3b 精准甜点设计（目标：0.6–0.9 m/s 全 PASS、valid_air_pct = 12%–16%、busI2 ≤ 0.28、combined 全档 < 98 N·m / 0 ms > 100）：
  1. 将腾空温和收回护机甜点：AIR 目标由 18–22 mm 收至 13–17 mm，FLIGHT 由 140/5600 回调至 100/3600，
     保留防单脚擦地硬罚（< 6 mm, 40·e + 1800·e²），SWING 回调至 44 mm / 24/480；
  2. 直击右膝超百与并发发热：活动期负载起罚收严至 0.66×limit (85.8 N·m)、权 1.1，
     对双侧 hip_roll (1.40×) 与双侧 knee_pitch (1.45×) 同步加权压峰，并发母线热惩罚由 0.60 提至 1.05，
     落地缓冲提至 0.07 / -0.36 m/s；
  3. 完整保留 6.2b 零静差跟速与笔直锁直（0.40/1.60/2.20/1.00）及 OutputSpec62 对称 ±0.05 rad 课程。
"""

from __future__ import annotations

from dataclasses import replace

import torch

from supermimic.f46 import allocate_fields
from supermimic.f61 import (
  CONTACT_CLEARANCE,
  CONTACT_CLEAR_STIFF,
  CONTACT_SLIP_STIFF,
  LR_SCHEDULE,
  SMOKE_WARMUP_STEPS,
  WARMUP_STEPS,
  actor_lr_for,
)
from supermimic.f61b import (
  PROFILE_NAMES,
  PROFILE_WEIGHTS,
  STAGE_PHASE_RATIOS,
  freeze_velocity_normalizer_61b,
  labels_61b,
  reset_table_61b,
)
from supermimic.f62 import (
  OutputSpec62,
  STAGE_CFG_62,
)
from supermimic.f62b import Jog62b
from supermimic.jog60_data import balance

GROUPS = ("J63B",)

# 6.3b 护机甜点腾空（目标 1 kHz 12%–16%）专属超参
AIR_TARGET_MIN_63B = 0.013
AIR_TARGET_MAX_63B = 0.017
FLIGHT_LIN_63B = 100.0
FLIGHT_QUAD_63B = 3600.0
# 参考腾空帧防单脚擦地（保留以防退回 6.1b 擦地切换，同时量级温和避免过跳）
AIR_STICK_CLEARANCE_63B = 0.006
AIR_STICK_LIN_63B = 40.0
AIR_STICK_QUAD_63B = 1800.0
SWING_TARGET_MAX_63B = 0.044
SWING_LIN_63B = 24.0
SWING_QUAD_63B = 480.0
LANDING_STIFF_63B = 0.07
LANDING_VEL_THRESH_63B = 0.36

# 保留 6.2b 已验证零静差跟速与笔直锁直配比
DRIFT_X_WEIGHT_63B = 0.40
DRIFT_Y_WEIGHT_63B = 1.60
DRIFT_YAW_WEIGHT_63B = 2.20
TRACK_VX_WEIGHT_63B = 1.00

# 6.3b 防过流/防烧保险丝红线超参（压 busI2 <= 0.28，压 combined 双膝 + 双髋 Roll < 98 N·m）
LOAD_STAND_THRESH_63B = 0.65
LOAD_ACTIVE_THRESH_63B = 0.66
LOAD_ACTIVE_WEIGHT_63B = 1.1
HIP_ROLL_LOAD_SCALE_63B = 1.40
KNEE_PITCH_LOAD_SCALE_63B = 1.45
BUS_HEAT_WEIGHT_63B = 1.05


def build_leg_load_weights_63b(
  joint_names: list[str],
  leg_indices: torch.Tensor,
  hip_roll_scale: float,
  knee_pitch_scale: float,
) -> torch.Tensor:
  """为 8 髋膝构造分轴负载权重：同时对双侧 hip_roll 与双侧 knee_pitch 专项加权压峰。"""
  weights = []
  for i in leg_indices.tolist():
    name = joint_names[int(i)]
    if "_hip_roll_" in name:
      weights.append(hip_roll_scale)
    elif "_knee_pitch_" in name:
      weights.append(knee_pitch_scale)
    else:
      weights.append(1.0)
  return torch.tensor(weights, dtype=torch.float32, device=leg_indices.device)


def configure(args) -> None:
  """配置 6.3b 从 0 训练参数：标准 3 维速度任务（run_mode=False，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f63b_group not in GROUPS:
    raise ValueError(f"F1 6.3b requires group {GROUPS}, got {cfg.f63b_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 64, 65)]
  earlier += [getattr(cfg, "f61b_group", ""), getattr(cfg, "f62b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.3b is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.3b requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f63b_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=False)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f63b"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog63b(Jog62b):
  """6.3b 护机甜点腾空慢跑钩子：12%–16% 真实腾空 + 双膝/双髋Roll同步压峰 + 低 busI2 + 468D 接口。"""

  load_stand_thresh = LOAD_STAND_THRESH_63B
  load_active_thresh = LOAD_ACTIVE_THRESH_63B
  load_active_weight = LOAD_ACTIVE_WEIGHT_63B
  hip_roll_load_scale = HIP_ROLL_LOAD_SCALE_63B
  knee_pitch_load_scale = KNEE_PITCH_LOAD_SCALE_63B
  bus_heat_weight = BUS_HEAT_WEIGHT_63B
  log_tag = "[6.3b]"

  def __init__(self, runner, actor) -> None:
    super().__init__(runner, actor)
    joint_names = list(runner.env.unwrapped.scene["robot"].joint_names)
    self.leg_load_weights = build_leg_load_weights_63b(
      joint_names,
      self.legs,
      self.hip_roll_load_scale,
      self.knee_pitch_load_scale,
    )

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 防滑 + 温和单支撑摆动脚提膝离地
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_63B)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_63B * swing_err + SWING_QUAD_63B * swing_err.square())
    contact = contact + swing

    # 2. 护机甜点腾空（13–17 mm）+ 参考 air 帧单脚 < 6 mm 防擦地硬罚
    target = self.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_63B, AIR_TARGET_MAX_63B)
    min_h = height.amin(-1)
    air_err = (target - min_h).relu()
    stick_err = (AIR_STICK_CLEARANCE_63B - height).relu()
    stick_pen = (AIR_STICK_LIN_63B * stick_err + AIR_STICK_QUAD_63B * stick_err.square()).sum(-1)
    flight = air * (FLIGHT_LIN_63B * air_err + FLIGHT_QUAD_63B * air_err.square() + stick_pen)

    # 3. 加强落地缓冲（减轻膝关节着地峰值冲击）
    landing = (
      LANDING_STIFF_63B
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_63B).relu().square()).sum(-1)
    )

    # 4. 保留 6.2b 已验证的笔直锁直与零静差局部前向跟速
    xy_err = pos[:, 0, :2] - reference[0][:, 0, :2]
    drift_xy = DRIFT_X_WEIGHT_63B * xy_err[:, 0].square() + DRIFT_Y_WEIGHT_63B * xy_err[:, 1].square()
    drift_yaw = DRIFT_YAW_WEIGHT_63B * self._yaw_error(rot, reference).square()
    v_body_x = (rot[:, 0, :, 0] * vel[:, 0]).sum(-1)
    track_vx = TRACK_VX_WEIGHT_63B * (v_body_x - self.cmd_vx[frames]).square()
    drift = drift_xy + drift_yaw + track_vx

    terms = tuple(active * value for value in (contact, flight, landing, drift))
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details


__all__ = [
  "AIR_STICK_CLEARANCE_63B",
  "AIR_STICK_LIN_63B",
  "AIR_STICK_QUAD_63B",
  "AIR_TARGET_MAX_63B",
  "AIR_TARGET_MIN_63B",
  "BUS_HEAT_WEIGHT_63B",
  "DRIFT_X_WEIGHT_63B",
  "DRIFT_YAW_WEIGHT_63B",
  "DRIFT_Y_WEIGHT_63B",
  "FLIGHT_LIN_63B",
  "FLIGHT_QUAD_63B",
  "GROUPS",
  "HIP_ROLL_LOAD_SCALE_63B",
  "KNEE_PITCH_LOAD_SCALE_63B",
  "LANDING_STIFF_63B",
  "LANDING_VEL_THRESH_63B",
  "LOAD_ACTIVE_THRESH_63B",
  "LOAD_ACTIVE_WEIGHT_63B",
  "LOAD_STAND_THRESH_63B",
  "LR_SCHEDULE",
  "OutputSpec62",
  "PROFILE_NAMES",
  "PROFILE_WEIGHTS",
  "STAGE_CFG_62",
  "STAGE_PHASE_RATIOS",
  "SWING_LIN_63B",
  "SWING_QUAD_63B",
  "SWING_TARGET_MAX_63B",
  "TRACK_VX_WEIGHT_63B",
  "Jog63b",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights_63b",
  "configure",
  "freeze_velocity_normalizer_61b",
  "labels_61b",
  "reset_table_61b",
]
