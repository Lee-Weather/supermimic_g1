"""6.2b：从 0 训练 0.6–0.9 m/s 真实高腾空安全慢跑（标准 3 维 / 468D 速度接口）。

针对 6.1b 实测结果（扭矩极低仅 68.7/88.9 N·m、跟速走直极佳，但 1 kHz 有效腾空 0.00% 擦地切换）的精准重构：
  1. 强力打通双脚物理腾空（目标 10%–16%）：FLIGHT 60/2400 -> 140/5600（2.33×），参考 air 帧目标下限锁定
     clamp(18, 22 mm)，并新增参考 air 帧内任意单脚 < 8 mm 的防擦地硬罚（60·e + 3000·e²）；SWING 提至 28/560；
  2. 守住 < 100 N·m 电气红线：活动期负载起罚收严至 0.70×limit (91 N·m)、权恢复 1.0，hip_roll 专项 1.3×，
     叠加温和并发热惩罚 0.6·mean((τ/lim)²) 与 0.06 落地缓冲（起罚 -0.40 m/s）；
  3. 保留 6.1b 笔直锁直与线性跟速：0.40·Δx² + 1.60·Δy² + 2.20·Δyaw² + 1.00·(v_body_x - cmd_vx)²；
  4. 升级 OutputSpec62 对称双踝至 ±0.05 rad 课程极值，一并拿下 ankle -0.05 压测。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
  Jog62,
  OutputSpec62,
  STAGE_CFG_62,
  build_leg_load_weights,
)
from supermimic.jog60_data import balance

GROUPS = ("J62B",)

# 6.2b 真实物理腾空慢跑专属超参
AIR_TARGET_MIN_62B = 0.018
AIR_TARGET_MAX_62B = 0.022
FLIGHT_LIN_62B = 140.0
FLIGHT_QUAD_62B = 5600.0
# 参考腾空帧防单脚擦地硬罚（打断“一脚高、另一脚贴地 2 mm”伪腾空）
AIR_STICK_CLEARANCE_62B = 0.008
AIR_STICK_LIN_62B = 60.0
AIR_STICK_QUAD_62B = 3000.0
SWING_TARGET_MAX_62B = 0.048
SWING_LIN_62B = 28.0
SWING_QUAD_62B = 560.0
LANDING_STIFF_62B = 0.06
LANDING_VEL_THRESH_62B = 0.40

# 保留 6.1b 已验证笔直的锁直与线性跟速配比
DRIFT_X_WEIGHT_62B = 0.40
DRIFT_Y_WEIGHT_62B = 1.60
DRIFT_YAW_WEIGHT_62B = 2.20
TRACK_VX_WEIGHT_62B = 1.00

# 6.2b 硬件电气红线超参
LOAD_STAND_THRESH_62B = 0.65
LOAD_ACTIVE_THRESH_62B = 0.70
LOAD_ACTIVE_WEIGHT_62B = 1.0
HIP_ROLL_LOAD_SCALE_62B = 1.3
BUS_HEAT_WEIGHT_62B = 0.6


def configure(args) -> None:
  """配置 6.2b 从 0 训练参数：标准 3 维速度任务（run_mode=False，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f62b_group not in GROUPS:
    raise ValueError(f"F1 6.2b requires group {GROUPS}, got {cfg.f62b_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 64, 65)]
  earlier += [getattr(cfg, "f61b_group", ""), getattr(cfg, "f63b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.2b is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.2b requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f62b_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=False)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f62b"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog62b(Jog62):
  """6.2b 前向真实腾空慢跑钩子：强腾空 + 防擦地硬罚 + 0.70× 电气红线 + 468D 接口。"""

  load_stand_thresh = LOAD_STAND_THRESH_62B
  load_active_thresh = LOAD_ACTIVE_THRESH_62B
  load_active_weight = LOAD_ACTIVE_WEIGHT_62B
  hip_roll_load_scale = HIP_ROLL_LOAD_SCALE_62B
  bus_heat_weight = BUS_HEAT_WEIGHT_62B
  log_tag = "[6.2b]"

  def __init__(self, runner, actor) -> None:
    super().__init__(runner, actor)
    freeze_velocity_normalizer_61b(actor)

  def init_jog(self, runner) -> None:
    motion = runner.motion
    path = Path(self.motion_cmd.cfg.motion_file)
    self.labels, profile, self.support, self.gate, self.cmd_vx = labels_61b(path, motion)
    self.gate = self.gate.float()
    self.forward = self.labels != 0
    self.groups, self.targets, self.bin_labels = reset_table_61b(
      self.labels, profile, self.motion_cmd.bin_count, motion.motion_ends
    )
    self.init_geometry(runner.env.unwrapped.sim.mj_model, motion)
    self.samples = self.gate.new_zeros(4)
    self.stage = -1
    self.current_lr = LR_SCHEDULE[0][1]
    self.proportions = self.targets[0].clone()
    self.smoke = runner.cfg.max_iterations == 200
    self.warmup_steps = SMOKE_WARMUP_STEPS if self.smoke else WARMUP_STEPS
    self._init_stage0_cfg()
    print(
      f"{self.log_tag} reset counts = stand/start/jog/stop, 468 -> 29 (vx,0,0), warmup",
      self.warmup_steps,
      "lr0",
      self.current_lr,
      "L_active=",
      self.load_active_thresh,
      "hip_roll_scale=",
      self.hip_roll_load_scale,
      flush=True,
    )

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 防滑 + 强化单支撑摆动脚提膝离地
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_62B)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_62B * swing_err + SWING_QUAD_62B * swing_err.square())
    contact = contact + swing

    # 2. 强力腾空激励 + 参考 air 帧单脚 < 8 mm 防擦地硬罚（确保双脚真正同时断开接触）
    target = self.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_62B, AIR_TARGET_MAX_62B)
    air_err = (target - height.amin(-1)).relu()
    stick_err = (AIR_STICK_CLEARANCE_62B - height).relu()
    air_stick = (AIR_STICK_LIN_62B * stick_err + AIR_STICK_QUAD_62B * stick_err.square()).sum(-1)
    flight = air * (FLIGHT_LIN_62B * air_err + FLIGHT_QUAD_62B * air_err.square() + air_stick)

    # 3. 落地向下足速冲击抑制
    landing = (
      LANDING_STIFF_62B
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_62B).relu().square()).sum(-1)
    )

    # 4. 直线慢跑锁直 + 骨盆局部前向跟速
    dx = pos[:, 0, 0] - reference[0][:, 0, 0]
    dy = pos[:, 0, 1] - reference[0][:, 0, 1]
    v_body_x = (rot[:, 0, :, 0] * vel[:, 0]).sum(-1)
    vx_err = v_body_x - self.cmd_vx[frames]
    drift = (
      DRIFT_X_WEIGHT_62B * dx.square()
      + DRIFT_Y_WEIGHT_62B * dy.square()
      + DRIFT_YAW_WEIGHT_62B * self._yaw_error(rot, reference).square()
      + TRACK_VX_WEIGHT_62B * vx_err.square()
    )

    terms = tuple(active * value for value in (contact, flight, landing, drift))
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details


__all__ = [
  "AIR_STICK_CLEARANCE_62B",
  "AIR_STICK_LIN_62B",
  "AIR_STICK_QUAD_62B",
  "AIR_TARGET_MAX_62B",
  "AIR_TARGET_MIN_62B",
  "BUS_HEAT_WEIGHT_62B",
  "DRIFT_X_WEIGHT_62B",
  "DRIFT_Y_WEIGHT_62B",
  "DRIFT_YAW_WEIGHT_62B",
  "FLIGHT_LIN_62B",
  "FLIGHT_QUAD_62B",
  "GROUPS",
  "HIP_ROLL_LOAD_SCALE_62B",
  "LANDING_STIFF_62B",
  "LANDING_VEL_THRESH_62B",
  "LOAD_ACTIVE_THRESH_62B",
  "LOAD_ACTIVE_WEIGHT_62B",
  "LOAD_STAND_THRESH_62B",
  "LR_SCHEDULE",
  "OutputSpec62",
  "PROFILE_NAMES",
  "PROFILE_WEIGHTS",
  "STAGE_CFG_62",
  "STAGE_PHASE_RATIOS",
  "SWING_LIN_62B",
  "SWING_QUAD_62B",
  "SWING_TARGET_MAX_62B",
  "TRACK_VX_WEIGHT_62B",
  "Jog62b",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights",
  "configure",
  "freeze_velocity_normalizer_61b",
  "labels_61b",
  "reset_table_61b",
]
