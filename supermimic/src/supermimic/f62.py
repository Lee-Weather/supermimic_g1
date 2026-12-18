"""6.2：从 0 训练护机低载、零漂移、高腾空原地小跑（469D 接口）。

针对 6.1 实测暴露的两大短板（combined 下 hip_roll 达 123 N·m / 30 s 右漂 3.4 m / ankle -0.05 跌倒）的精准重构：
  1. 护机甜点腾空（目标 10%–15%）：AIR_TARGET_MAX 25->16 mm，FLIGHT 80/3200->50/2000，SWING 30/600->24/480；
  2. 彻底锁死慢漂：位置/偏航权放大 5×（2.0·Δxy² + 2.5·Δyaw²）+ 新增活动期水平速度归零惩罚 3.0·(v_x² + v_y²)；
  3. 防烧保险丝与 DCU 断帧：活动期负载起罚收严至 0.65×limit (84.5 N·m)、权恢复 1.0，双侧 hip_roll 专项 1.6×，
     并新增 8 髋膝并发 I² 热负载惩罚 1.2·mean((τ/lim)²) 与 0.08 落地缓冲（起罚 -0.35 m/s）；
  4. 负踝抗扰：OutputSpec62 对称双踝拓宽至 [-0.055, +0.055]，Stage 1/2 覆盖 ±0.05 rad 极值。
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
  STAGE_STEPS,
  WARMUP_STEPS,
  Jog61,
  actor_lr_for,
  freeze_velocity_normalizer,
  reset_table_61,
  start_left_lift_clips,
  yaw_from_quat,
  yaw_from_rot,
)
from supermimic.jog60_data import balance, labels

GROUPS = ("J62",)

# 6.2 护机低载 + 零漂移原地小跑专属超参
AIR_TARGET_MAX_62 = 0.016
FLIGHT_LIN_62 = 50.0
FLIGHT_QUAD_62 = 2000.0
SWING_TARGET_MAX_62 = 0.045
SWING_LIN_62 = 24.0
SWING_QUAD_62 = 480.0
LANDING_STIFF_62 = 0.08
LANDING_VEL_THRESH_62 = 0.35
DRIFT_XY_WEIGHT_62 = 2.0
DRIFT_YAW_WEIGHT_62 = 2.5
DRIFT_VXY_WEIGHT_62 = 3.0

# 6.2 防过流/防烧保险丝负载超参
LOAD_STAND_THRESH_62 = 0.65
LOAD_ACTIVE_THRESH_62 = 0.65
LOAD_ACTIVE_WEIGHT_62 = 1.0
HIP_ROLL_LOAD_SCALE_62 = 1.6
BUS_HEAT_WEIGHT_62 = 1.2

# 6.2 三阶段对称课程（双踝拓宽至 ±0.05 rad 覆盖负踝 -0.05 压测）
STAGE_CFG_62 = (
  dict(
    nominal=0.85,
    combo=0.0,
    legs=(1.0, 0.85),
    waist=(1.0,),
    ankle=0.015,
  ),
  dict(
    nominal=0.60,
    combo=0.0,
    legs=(1.0, 0.85, 0.72, 0.58),
    waist=(1.0, 0.90, 0.82, 0.75),
    ankle=0.05,
  ),
  dict(
    nominal=0.55,
    combo=0.20,
    legs=(1.0, 0.85, 0.72, 0.58),
    waist=(1.0, 0.90, 0.82, 0.75),
    ankle=0.05,
  ),
)


def configure(args) -> None:
  """配置 6.2 从 0 训练参数：4 维原地小跑任务（run_mode=True，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f62_group not in GROUPS:
    raise ValueError(f"F1 6.2 requires group {GROUPS}, got {cfg.f62_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 63, 64, 65)]
  earlier += [getattr(cfg, "f61b_group", ""), getattr(cfg, "f62b_group", ""), getattr(cfg, "f63b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.2 is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.2 requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f62_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=True)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f62"] = EventTermCfg(mode="startup", func=allocate_fields)


class OutputSpec62:
  """6.2 / 6.2b 共用 3 维 SimContext：[8髋膝比例, 对称双踝偏移 ±0.055, 腰部 Pitch 比例]（104D）。"""

  name = "f62"
  dim = 3

  def bind(self, env):
    self.raw = torch.zeros(env.num_envs, 3, device=env.device)
    self.raw[:, 0] = 1.0
    self.raw[:, 2] = 1.0
    return [(0.58, 1.0), (-0.055, 0.055), (0.75, 1.0)]

  def read(self, env):
    return self.raw


def build_leg_load_weights(joint_names: list[str], leg_indices: torch.Tensor, hip_roll_scale: float) -> torch.Tensor:
  """为 8 髋膝构造分轴负载权重向量（对双侧 hip_roll 单独加权压峰）。"""
  weights = [
    hip_roll_scale if "_hip_roll_" in joint_names[int(i)] else 1.0
    for i in leg_indices.tolist()
  ]
  return torch.tensor(weights, dtype=torch.float32, device=leg_indices.device)


class Jog62(Jog61):
  """6.2 原地小跑训练钩子：低载防烧保险丝 + 水平速度/位置强锁漂 + 护机腾空 + ±0.05 对称踝课程。"""

  load_stand_thresh = LOAD_STAND_THRESH_62
  load_active_thresh = LOAD_ACTIVE_THRESH_62
  load_active_weight = LOAD_ACTIVE_WEIGHT_62
  hip_roll_load_scale = HIP_ROLL_LOAD_SCALE_62
  bus_heat_weight = BUS_HEAT_WEIGHT_62
  log_tag = "[6.2]"

  def __init__(self, runner, actor) -> None:
    super().__init__(runner, actor)
    joint_names = list(runner.env.unwrapped.scene["robot"].joint_names)
    self.leg_load_weights = build_leg_load_weights(
      joint_names, self.legs, self.hip_roll_load_scale
    )

  def _init_stage0_cfg(self) -> None:
    cfg0 = STAGE_CFG_62[0]
    self.nominal_prob = cfg0["nominal"]
    self.combo_prob = cfg0["combo"]
    self.ankle_limit = cfg0["ankle"]
    self.leg_levels = self.spec.raw.new_tensor(cfg0["legs"])
    self.waist_levels = self.spec.raw.new_tensor(cfg0["waist"])

  def init_jog(self, runner) -> None:
    motion = runner.motion
    path = Path(self.motion_cmd.cfg.motion_file)
    self.labels, source, self.support, self.gate = labels(path, motion)
    self.gate = self.gate.float()
    self.forward = self.labels != 0
    self.groups, self.targets, self.bin_labels = reset_table_61(
      self.labels, source, self.support, self.motion_cmd.bin_count, motion.motion_ends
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
      f"{self.log_tag} reset counts = stand/start/jog/stop, 469 -> 29, warmup",
      self.warmup_steps,
      "lr0",
      self.current_lr,
      "L_active=",
      self.load_active_thresh,
      "hip_roll_scale=",
      self.hip_roll_load_scale,
      flush=True,
    )

  def curriculum(self, step: int) -> None:
    progress = step * 400 if self.smoke else step
    stage = int(progress >= STAGE_STEPS[0]) + int(progress >= STAGE_STEPS[1])
    if stage == self.stage:
      return
    self.stage = stage
    self.proportions.copy_(self.targets[stage])
    cfg = STAGE_CFG_62[stage]
    self.nominal_prob = cfg["nominal"]
    self.combo_prob = cfg["combo"]
    self.ankle_limit = cfg["ankle"]
    self.leg_levels = self.spec.raw.new_tensor(cfg["legs"])
    self.waist_levels = self.spec.raw.new_tensor(cfg["waist"])
    print(
      f"{self.log_tag} curriculum",
      step,
      "stage=",
      stage,
      "nom_p=",
      self.nominal_prob,
      "combo_p=",
      self.combo_prob,
      "leg=",
      self.leg_levels.tolist(),
      "waist=",
      self.waist_levels.tolist(),
      "ankle=±",
      self.ankle_limit,
      "reset=",
      self.proportions.view(-1, 4).sum(0).tolist(),
      flush=True,
    )

  def maybe_update_lr(self, step: int, policy_learner) -> None:
    target = actor_lr_for(step, smoke=self.smoke)
    if target != self.current_lr:
      self.current_lr = target
      policy_learner.set_actor_lr(target)
      print(f"{self.log_tag} actor_lr -> {target:.2e} at step {step}", flush=True)

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 防滑 + 单支撑摆动脚防粘地
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_62)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_62 * swing_err + SWING_QUAD_62 * swing_err.square())
    contact = contact + swing

    # 2. 护机甜点腾空（16 mm 目标上限，抑制过度高跳砸地）
    target = self.ref_height[frames].amin(-1).clamp(0.0, AIR_TARGET_MAX_62)
    air_err = (target - height.amin(-1)).relu()
    flight = air * (FLIGHT_LIN_62 * air_err + FLIGHT_QUAD_62 * air_err.square())

    # 3. 加强落地缓冲（减缓向下足速冲击）
    landing = (
      LANDING_STIFF_62
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_62).relu().square()).sum(-1)
    )

    # 4. 强锁原地漂移：位置 5× + 偏航 5× + 活动期水平速度归零（掐死 0.11 m/s 慢漂）
    drift_xy = DRIFT_XY_WEIGHT_62 * (pos[:, 0, :2] - reference[0][:, 0, :2]).square().sum(-1)
    drift_yaw = DRIFT_YAW_WEIGHT_62 * self._yaw_error(rot, reference).square()
    drift_vxy = DRIFT_VXY_WEIGHT_62 * vel[:, 0, :2].square().sum(-1)
    drift = drift_xy + drift_yaw + drift_vxy

    terms = tuple(active * value for value in (contact, flight, landing, drift))
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    gate = self.gate[frames]

    # 1. 站稳项 S
    xy = vel[:, 0, :2].square().sum(-1)
    pitch_lean = rot[:, self.torso, 2, 0].square()
    roll_lean = rot[:, self.torso, 2, 2].square()
    waist_p = after[:, self.waist].square()
    waist_r = after[:, self.waist_roll].square()
    feet = self.feet
    rz = rot[:, feet, 2]
    base = pos[:, feet, 2] - 0.034 * rz[..., 2]
    toe = base + 0.10 * rz[..., 0]
    heel = base - 0.09 * rz[..., 0]
    lifted = (heel - toe).amin(-1).sub(0.01).relu()
    stable = gate * (
      0.5 * xy
      + 1.5 * pitch_lean
      + 0.8 * roll_lean
      + 1.8 * waist_p
      + 0.8 * waist_r
      + 40.0 * lifted.square()
    )

    # 2. 6.2 步态项
    gait, details = self.gait_penalty(frames, body, reference, after, toe, heel)

    # 3. 6.2 防烧保险丝负载项 L：收严阈值 + hip_roll 专项加权 + 8 髋膝并发 I² 热负载项
    gains = self.ctx.mean + ctx * self.ctx.scale
    target = self.dyn.proc(executed)[:, self.legs].clamp(
      self.bounds[:, 0], self.bounds[:, 1]
    )
    tau = self.kp * gains[:, self.kcol] * (target - q[:, self.legs])
    tau = tau - self.kd * gains[:, self.dcol] * dq[:, self.legs]
    rel_tau = tau.abs() / self.limit
    standing = gate > 0.5
    thresh = torch.where(
      standing,
      torch.full_like(gate, self.load_stand_thresh),
      torch.full_like(gate, self.load_active_thresh),
    )
    excess = (rel_tau - thresh[:, None]).relu()
    mix = (excess + 4.0 * excess.square()) * self.leg_load_weights[None, :]
    weight = torch.where(
      standing,
      torch.ones_like(gate),
      torch.full_like(gate, self.load_active_weight),
    )
    # 并发母线热代理 mean((tau/lim)²)，在全时段柔和压低整机持续发热 I²t
    bus_heat = self.bus_heat_weight * rel_tau.square().mean(-1)
    overload = (8.0 * mix.amax(-1) + 4.0 * mix.mean(-1)) * weight + bus_heat

    stats = torch.stack(
      [gait.mean(), stable.mean(), overload.mean(), tau.abs().amax(), gate.mean(), *details]
    ).detach()
    return gait + self.stand * stable + self.load * overload, stats


__all__ = [
  "AIR_TARGET_MAX_62",
  "BUS_HEAT_WEIGHT_62",
  "DRIFT_VXY_WEIGHT_62",
  "DRIFT_XY_WEIGHT_62",
  "DRIFT_YAW_WEIGHT_62",
  "FLIGHT_LIN_62",
  "FLIGHT_QUAD_62",
  "GROUPS",
  "HIP_ROLL_LOAD_SCALE_62",
  "LANDING_STIFF_62",
  "LANDING_VEL_THRESH_62",
  "LOAD_ACTIVE_THRESH_62",
  "LOAD_ACTIVE_WEIGHT_62",
  "LOAD_STAND_THRESH_62",
  "LR_SCHEDULE",
  "OutputSpec62",
  "STAGE_CFG_62",
  "SWING_LIN_62",
  "SWING_QUAD_62",
  "SWING_TARGET_MAX_62",
  "Jog62",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights",
  "configure",
  "freeze_velocity_normalizer",
  "reset_table_61",
  "start_left_lift_clips",
  "yaw_from_quat",
  "yaw_from_rot",
]
