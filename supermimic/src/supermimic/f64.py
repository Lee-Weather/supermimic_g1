"""6.4：基于低腾空 3 帧弹道数据集 jog_inplace_v0.3 从 0 训练护机甜点腾空（10%–14%）+ 零单脚定身 + 低载原地小跑（469D 接口）。

针对 6.1/6.2/6.3 三版原地小跑实证规律的治本重构：
  - 数据源头治本：使用 datasets/jog_inplace_v0.3（每步对称 3 帧 = 60 ms / ~15% 稳态腾空、净空 11.0–13.5 mm、
    双踝 [-0.42, +0.44] 全量硬件 FK 0 OOB、严格 COM_az = -9.81 m/s²），从根源消除 20.3% 数据集在“0% 贴地”
    与“22%–27% 过跳”之间的两极跃变；
  - 精准匹配参考的护机甜点腾空：AIR 目标锁定 clamp(10, 13.5 mm)，FLIGHT = 80/2800，轻防擦地 < 5 mm (25/1200)，
    SWING 上限收至 40 mm (22/420) 彻底杜绝 6.3-70k 甩腿触发 ankle_fk_oob；
  - 杜绝 6.3-80k 单脚定身并稳控漂移：DRIFT_VXY 由 4.0 回调至 1.5（保留换脚水平动能），DRIFT_XY = 2.2 / YAW = 2.5；
  - 守住 < 95 N·m / 0 ms > 100 N·m / busI2 <= 0.25 电气红线：活动期 L 起罚 0.65×limit (84.5 N·m)、权 1.05，
    同步对双侧 hip_roll (1.55×) 与双侧 knee_pitch (1.40×) 加权压峰，bus_heat = 0.85，landing = 0.07 / -0.35 m/s。
"""

from __future__ import annotations

from dataclasses import replace

from supermimic.f46 import allocate_fields
from supermimic.f61 import (
  CONTACT_CLEARANCE,
  CONTACT_CLEAR_STIFF,
  CONTACT_SLIP_STIFF,
  LR_SCHEDULE,
  SMOKE_WARMUP_STEPS,
  STAGE_STEPS,
  WARMUP_STEPS,
  actor_lr_for,
  freeze_velocity_normalizer,
  reset_table_61,
  start_left_lift_clips,
  yaw_from_quat,
  yaw_from_rot,
)
from supermimic.f62 import (
  Jog62,
  OutputSpec62,
  STAGE_CFG_62,
)
from supermimic.f63b import build_leg_load_weights_63b
from supermimic.jog60_data import balance

GROUPS = ("J64",)

# 6.4 护机低腾空（匹配 jog_inplace_v0.3 3 帧 11–13.5 mm 弹道参考）
AIR_TARGET_MIN_64 = 0.010
AIR_TARGET_MAX_64 = 0.0135
FLIGHT_LIN_64 = 80.0
FLIGHT_QUAD_64 = 2800.0
AIR_STICK_CLEARANCE_64 = 0.005
AIR_STICK_LIN_64 = 25.0
AIR_STICK_QUAD_64 = 1200.0
SWING_TARGET_MAX_64 = 0.040
SWING_LIN_64 = 22.0
SWING_QUAD_64 = 420.0
LANDING_STIFF_64 = 0.07
LANDING_VEL_THRESH_64 = 0.35

# 6.4 原地锁漂（适度 v_xy=1.5 杜绝 6.3-80k 单脚定身，保持 xy/yaw 强锁位）
DRIFT_XY_WEIGHT_64 = 2.2
DRIFT_YAW_WEIGHT_64 = 2.5
DRIFT_VXY_WEIGHT_64 = 1.5

# 6.4 电气护机红线（双侧 hip_roll + knee_pitch 同步压峰，busI2 <= 0.25）
LOAD_STAND_THRESH_64 = 0.65
LOAD_ACTIVE_THRESH_64 = 0.65
LOAD_ACTIVE_WEIGHT_64 = 1.05
HIP_ROLL_LOAD_SCALE_64 = 1.55
KNEE_PITCH_LOAD_SCALE_64 = 1.40
BUS_HEAT_WEIGHT_64 = 0.85


def configure(args) -> None:
  """配置 6.4 从 0 训练参数：4 维原地小跑任务（run_mode=True，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f64_group not in GROUPS:
    raise ValueError(f"F1 6.4 requires group {GROUPS}, got {cfg.f64_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 65)]
  earlier += [getattr(cfg, "f61b_group", ""), getattr(cfg, "f62b_group", ""), getattr(cfg, "f63b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.4 is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.4 requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f64_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=True)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f64"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog64(Jog62):
  """6.4 低腾空原地小跑钩子：匹配 3 帧弹道参考 + 双髋Roll/双膝同步压峰 + 防单脚定身。"""

  load_stand_thresh = LOAD_STAND_THRESH_64
  load_active_thresh = LOAD_ACTIVE_THRESH_64
  load_active_weight = LOAD_ACTIVE_WEIGHT_64
  hip_roll_load_scale = HIP_ROLL_LOAD_SCALE_64
  knee_pitch_load_scale = KNEE_PITCH_LOAD_SCALE_64
  bus_heat_weight = BUS_HEAT_WEIGHT_64
  log_tag = "[6.4]"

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

    # 1. 支撑脚防抬离 + 防滑 + 温和单支撑摆动脚提膝（40 mm 上限防 ankle_fk_oob）
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_64)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_64 * swing_err + SWING_QUAD_64 * swing_err.square())
    contact = contact + swing

    # 2. 低腾空甜点（10–13.5 mm）+ 轻防擦地（< 5 mm，仅托离地面不诱发过跳）
    target = self.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_64, AIR_TARGET_MAX_64)
    min_h = height.amin(-1)
    air_err = (target - min_h).relu()
    stick_err = (AIR_STICK_CLEARANCE_64 - height).relu()
    stick_pen = (AIR_STICK_LIN_64 * stick_err + AIR_STICK_QUAD_64 * stick_err.square()).sum(-1)
    flight = air * (FLIGHT_LIN_64 * air_err + FLIGHT_QUAD_64 * air_err.square() + stick_pen)

    # 3. 落地缓冲（减轻膝踝着地峰值冲击）
    landing = (
      LANDING_STIFF_64
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_64).relu().square()).sum(-1)
    )

    # 4. 锁位防漂但不抽干换脚动能（v_xy=1.5 杜绝单脚定身）
    drift_xy = DRIFT_XY_WEIGHT_64 * (pos[:, 0, :2] - reference[0][:, 0, :2]).square().sum(-1)
    drift_yaw = DRIFT_YAW_WEIGHT_64 * self._yaw_error(rot, reference).square()
    drift_vxy = DRIFT_VXY_WEIGHT_64 * vel[:, 0, :2].square().sum(-1)
    drift = drift_xy + drift_yaw + drift_vxy

    terms = tuple(active * value for value in (contact, flight, landing, drift))
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details


__all__ = [
  "AIR_STICK_CLEARANCE_64",
  "AIR_STICK_LIN_64",
  "AIR_STICK_QUAD_64",
  "AIR_TARGET_MAX_64",
  "AIR_TARGET_MIN_64",
  "BUS_HEAT_WEIGHT_64",
  "DRIFT_VXY_WEIGHT_64",
  "DRIFT_XY_WEIGHT_64",
  "DRIFT_YAW_WEIGHT_64",
  "FLIGHT_LIN_64",
  "FLIGHT_QUAD_64",
  "GROUPS",
  "HIP_ROLL_LOAD_SCALE_64",
  "KNEE_PITCH_LOAD_SCALE_64",
  "LANDING_STIFF_64",
  "LANDING_VEL_THRESH_64",
  "LOAD_ACTIVE_THRESH_64",
  "LOAD_ACTIVE_WEIGHT_64",
  "LOAD_STAND_THRESH_64",
  "LR_SCHEDULE",
  "OutputSpec62",
  "STAGE_CFG_62",
  "SWING_LIN_64",
  "SWING_QUAD_64",
  "SWING_TARGET_MAX_64",
  "Jog64",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights_63b",
  "configure",
  "freeze_velocity_normalizer",
  "reset_table_61",
  "start_left_lift_clips",
  "yaw_from_quat",
  "yaw_from_rot",
]
