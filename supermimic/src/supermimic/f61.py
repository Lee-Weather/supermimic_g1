"""6.1. From-scratch high-flight in-place jogging with explicit run_mode."""

from dataclasses import replace
from pathlib import Path

import torch

from supermimic.f46 import Walk46, allocate_fields
from supermimic.jog60_data import balance, labels, reset_table
from supermimic.jog60_gait import JogGait

GROUPS = ("J61",)

# 80k scratch schedule: 3e-4 -> 1.5e-4 -> 6e-5 -> 2e-5
LR_SCHEDULE = (
  (0, 3e-4),
  (25000, 1.5e-4),
  (50000, 6e-5),
  (70000, 2e-5),
)

STAGE_STEPS = (25000, 55000)
WARMUP_STEPS = 300
SMOKE_WARMUP_STEPS = 40
EXPLORE_NOISE = 0.35
LOAD_STAND_THRESH = 0.68
LOAD_ACTIVE_THRESH = 0.80
LOAD_ACTIVE_WEIGHT = 0.70
AIR_TARGET_MAX = 0.025
# 路线 B2：8× 强化腾空惩罚 + 单支撑摆动脚防粘地，彻底摧毁双脚微蹲不动点
FLIGHT_LIN = 80.0
FLIGHT_QUAD = 3200.0
SWING_TARGET_MAX = 0.050
SWING_LIN = 30.0
SWING_QUAD = 600.0
CONTACT_CLEARANCE = 0.008
CONTACT_CLEAR_STIFF = 40.0
CONTACT_SLIP_STIFF = 0.05
DRIFT_XY_WEIGHT = 0.4
DRIFT_YAW_WEIGHT = 0.5

# 三阶段采样配比（与 reset_table 的 targets 顺序一致）
STAGE_CFG = (
  dict(
    nominal=0.85,
    combo=0.0,
    legs=(1.0, 0.85),
    waist=(1.0,),
    ankle=0.01,
  ),
  dict(
    nominal=0.60,
    combo=0.0,
    legs=(1.0, 0.85, 0.72, 0.58),
    waist=(1.0, 0.90, 0.82, 0.75),
    ankle=0.04,
  ),
  dict(
    nominal=0.55,
    combo=0.20,
    legs=(1.0, 0.85, 0.72, 0.58),
    waist=(1.0, 0.90, 0.82, 0.75),
    ankle=0.04,
  ),
)


def configure(args):
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f61_group not in GROUPS:
    raise ValueError(f"F1 6.1 requires group {GROUPS}, got {cfg.f61_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 62, 63, 64, 65)]
  earlier += [getattr(cfg, "f61b_group", ""), getattr(cfg, "f62b_group", ""), getattr(cfg, "f63b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.1 is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.1 requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f61_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=True)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f61"] = EventTermCfg(mode="startup", func=allocate_fields)


class OutputSpec61:
  """6.1 专属 3 维 SimContext：[8髋膝比例, 对称双踝偏移, 腰部 Pitch 比例]（104D）。"""

  name = "f61"
  dim = 3

  def bind(self, env):
    self.raw = torch.zeros(env.num_envs, 3, device=env.device)
    self.raw[:, 0] = 1.0
    self.raw[:, 2] = 1.0
    return [(0.58, 1.0), (-0.04, 0.04), (0.75, 1.0)]

  def read(self, env):
    return self.raw


def actor_lr_for(step: int, smoke: bool = False) -> float:
  eff = step * 400 if smoke else step
  lr = LR_SCHEDULE[0][1]
  for threshold, value in LR_SCHEDULE:
    if eff >= threshold:
      lr = value
  return lr


def freeze_velocity_normalizer(actor) -> None:
  """Keep the 4D velocity goal at fixed mean=0/std=1 for scratch training."""
  norm = actor.goal_normalizers["velocity"]
  with torch.no_grad():
    norm._mean.zero_()
    if hasattr(norm, "_var"):
      norm._var.fill_(1.0)
    if hasattr(norm, "_std"):
      norm._std.fill_(1.0)


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat.unbind(-1)
  return torch.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))


def yaw_from_rot(rot: torch.Tensor) -> torch.Tensor:
  return torch.atan2(rot[..., 1, 0], rot[..., 0, 0])


def start_left_lift_clips(
  phase: torch.Tensor, support: torch.Tensor, motion_ends: torch.Tensor
) -> torch.Tensor:
  """判定每条 clip 活动期首个单支撑是否为右脚支撑（即先抬左脚），用于破除起跑对称死锁。"""
  starts = torch.cat([motion_ends.new_zeros(1), motion_ends[:-1]])
  out = torch.zeros(len(motion_ends), dtype=torch.bool, device=phase.device)
  for c, (s, e) in enumerate(zip(starts.tolist(), motion_ends.tolist(), strict=True)):
    ph = phase[s:e]
    sp = support[s:e]
    single = ((ph == 1) | (ph == 2)) & (sp[:, 0] != sp[:, 1])
    idx = torch.nonzero(single, as_tuple=False)
    if len(idx) == 0:
      raise ValueError(f"Clip {c} has no single-stance frame in active phase")
    k = int(idx[0, 0])
    # 右脚撑地、左脚离地 -> 先抬左脚
    out[c] = bool(sp[k, 1] and not sp[k, 0])
  return out


def reset_table_61(
  phase: torch.Tensor,
  source: torch.Tensor,
  support: torch.Tensor,
  bins: int,
  motion_ends: torch.Tensor,
):
  """6.1 专属重置表：起跑段与起跑前站立限定先抬左脚以破除对称死锁，稳态与停跑全量 50/50 镜像。"""
  idx = torch.arange(bins + 1, device=phase.device) * (len(phase) - 2) // bins
  lo, hi = idx[:-1], idx[1:] - 1
  clip = torch.searchsorted(motion_ends, lo, right=True)
  starts = torch.cat([motion_ends.new_zeros(1), motion_ends[:-1]])
  clip_start = starts[clip]
  left_lift = start_left_lift_clips(phase, support, motion_ends)[clip]
  # 起跑段（phase==1）与紧邻起跑前的站立段（clip 前半段的 phase==0）仅选先抬左脚 clip
  is_pre_start = (phase[lo] == 0) & (lo < clip_start + 120)
  sym_ok = (~((phase[lo] == 1) | is_pre_start)) | left_lift
  valid = (phase[lo] == phase[hi]) & (hi + 20 < motion_ends[clip]) & sym_ok
  ids = torch.unique(source)
  primary = ~torch.isin(ids, ids.new_tensor([14, 15, 16]))
  group = ((source[lo, None] == ids) & valid[:, None])[:, :, None] & (
    phase[lo, None, None] == torch.arange(4, device=lo.device)
  )
  if not group.any(0).all() or primary.all() or not primary.any():
    raise ValueError("Need main and extension clips with all four reset phases")
  targets = []
  for stage, ratios in enumerate(
    ((0.15, 0.15, 0.55, 0.15), (0.10, 0.10, 0.70, 0.10), (0.15, 0.20, 0.45, 0.20))
  ):
    share = primary.float() / primary.sum()
    if stage:
      share = 0.8 * share + 0.2 * (~primary).float() / (~primary).sum()
    targets.append((share[:, None] * share.new_tensor(ratios)).flatten())
  return group.flatten(1).float(), torch.stack(targets), phase[lo]


class Jog61(JogGait, Walk46):
  def __init__(self, runner, actor):
    super().__init__(runner, actor)
    freeze_velocity_normalizer(actor)

  def init_jog(self, runner):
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
    leg, waist, ankle = STAGE_CFG[0]["legs"], STAGE_CFG[0]["waist"], STAGE_CFG[0]["ankle"]
    self.nominal_prob = STAGE_CFG[0]["nominal"]
    self.combo_prob = STAGE_CFG[0]["combo"]
    self.ankle_limit = ankle
    self.leg_levels = self.spec.raw.new_tensor(leg)
    self.waist_levels = self.spec.raw.new_tensor(waist)
    print(
      "[6.1] reset counts = stand/start/jog/stop, 469 -> 29, warmup",
      self.warmup_steps,
      "lr0",
      self.current_lr,
      flush=True,
    )

  def weights(self, probs):
    return balance(probs, self.groups, self.proportions)

  def curriculum(self, step):
    progress = step * 400 if self.smoke else step
    stage = int(progress >= STAGE_STEPS[0]) + int(progress >= STAGE_STEPS[1])
    if stage == self.stage:
      return
    self.stage = stage
    self.proportions.copy_(self.targets[stage])
    cfg = STAGE_CFG[stage]
    self.nominal_prob = cfg["nominal"]
    self.combo_prob = cfg["combo"]
    self.ankle_limit = cfg["ankle"]
    self.leg_levels = self.spec.raw.new_tensor(cfg["legs"])
    self.waist_levels = self.spec.raw.new_tensor(cfg["waist"])
    print(
      "[6.1] curriculum",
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

  def maybe_update_lr(self, step, policy_learner):
    target = actor_lr_for(step, smoke=self.smoke)
    if target != self.current_lr:
      self.current_lr = target
      policy_learner.set_actor_lr(target)
      print(f"[6.1] actor_lr -> {target:.2e} at step {step}", flush=True)

  def explore(self, actions):
    """Warmup-only random exploration for world-model dynamics coverage."""
    return actions + EXPLORE_NOISE * torch.randn_like(actions)

  def reset(self, done):
    raw = self.spec.raw
    u, v, w, z = torch.rand(4, len(raw), device=raw.device)
    leg_scale = self.leg_levels[(u * len(self.leg_levels)).long()]
    waist_scale = self.waist_levels[(z * len(self.waist_levels)).long()]
    offset = (v * 2.0 - 1.0) * self.ankle_limit
    nominal = w < self.nominal_prob
    combo = (~nominal) & (w < self.nominal_prob + self.combo_prob)
    if self.stage == 0:
      # Preserve some pure-strength samples with zero ankle offset.
      offset = torch.where(v < 0.25, torch.zeros_like(offset), offset)
    else:
      # Symmetric stress extremes in both ankle directions.
      offset = torch.where(
        v > 0.90,
        torch.full_like(offset, self.ankle_limit),
        torch.where(v < 0.10, torch.full_like(offset, -self.ankle_limit), offset),
      )
    leg_scale = torch.where(nominal, torch.ones_like(leg_scale), leg_scale)
    waist_scale = torch.where(nominal, torch.ones_like(waist_scale), waist_scale)
    offset = torch.where(nominal, torch.zeros_like(offset), offset)
    if self.combo_prob > 0.0:
      sign = torch.where(
        v >= 0.5,
        torch.full_like(offset, self.ankle_limit),
        torch.full_like(offset, -self.ankle_limit),
      )
      leg_scale = torch.where(combo, self.leg_levels[-1].expand_as(leg_scale), leg_scale)
      waist_scale = torch.where(
        combo, self.waist_levels[-1].expand_as(waist_scale), waist_scale
      )
      offset = torch.where(combo, sign, offset)

    new_raw = torch.stack([leg_scale, offset, waist_scale], dim=-1)
    raw.copy_(torch.where(done.bool().view(-1, 1), new_raw, raw))

    s_leg = raw[:, 0:1]
    s_waist = raw[:, 2]
    self.model.actuator_gainprm[:, self.ctrl, 0] = self.gain * s_leg
    self.model.actuator_biasprm[:, self.ctrl, 1:3] = self.bias * s_leg[..., None]
    self.model.actuator_forcerange[:, self.ctrl] = self.force * s_leg[..., None]

    self.model.actuator_gainprm[:, self.waist_ctrl, 0] = self.waist_gain * s_waist
    self.model.actuator_biasprm[:, self.waist_ctrl, 1:3] = self.waist_bias * s_waist[:, None]
    self.model.actuator_forcerange[:, self.waist_ctrl] = self.waist_force * s_waist[:, None]

    self.model.qpos0[:, self.qadr] = self.qbase + raw[:, 1:2]
    sampled = self.labels[self.motion_cmd.time_steps]
    self.samples.scatter_add_(0, sampled, done.float().reshape(-1))

  def _yaw_error(self, rot, reference):
    if reference[1] is None:
      return rot.new_zeros(rot.shape[0])
    pred = yaw_from_rot(rot[:, 0])
    ref = reference[1]
    if ref.shape[-1] == 4:
      ref_yaw = yaw_from_quat(ref[:, 0])
    elif ref.shape[-1] == 3:
      ref_yaw = yaw_from_rot(ref[:, 0])
    else:
      return rot.new_zeros(rot.shape[0])
    delta = pred - ref_yaw
    return torch.atan2(torch.sin(delta), torch.cos(delta))

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    # 单支撑期摆动脚防粘地惩罚：严惩双脚微蹲不动点，迫使摆动脚按参考抬离地面
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN * swing_err + SWING_QUAD * swing_err.square())
    contact = contact + swing
    target = self.ref_height[frames].amin(-1).clamp(0.0, AIR_TARGET_MAX)
    air_err = (target - height.amin(-1)).relu()
    flight = air * (FLIGHT_LIN * air_err + FLIGHT_QUAD * air_err.square())
    landing = 0.025 * ((height < 0.025) * (-foot_v[..., 2] - 0.45).relu().square()).sum(-1)
    drift_xy = DRIFT_XY_WEIGHT * (pos[:, 0, :2] - reference[0][:, 0, :2]).square().sum(-1)
    drift = drift_xy + DRIFT_YAW_WEIGHT * self._yaw_error(rot, reference).square()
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

    # 1. 站稳项 S（站立门控保持不变）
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

    # 2. 6.1 步态项：高腾空 flight + 宽松支撑 contact + 落地 + 漂移/偏航
    gait, details = self.gait_penalty(frames, body, reference, after, toe, heel)

    # 3. 负载项 L：站立 0.68x/权重 1.0，活动跑段 0.80x/权重 0.7
    gains = self.ctx.mean + ctx * self.ctx.scale
    target = self.dyn.proc(executed)[:, self.legs].clamp(
      self.bounds[:, 0], self.bounds[:, 1]
    )
    tau = self.kp * gains[:, self.kcol] * (target - q[:, self.legs])
    tau = tau - self.kd * gains[:, self.dcol] * dq[:, self.legs]
    standing = gate > 0.5
    thresh = torch.where(
      standing,
      torch.full_like(gate, LOAD_STAND_THRESH),
      torch.full_like(gate, LOAD_ACTIVE_THRESH),
    )
    excess = (tau.abs() / self.limit - thresh[:, None]).relu()
    mix = excess + 4.0 * excess.square()
    weight = torch.where(
      standing,
      torch.ones_like(gate),
      torch.full_like(gate, LOAD_ACTIVE_WEIGHT),
    )
    overload = (8.0 * mix.amax(-1) + 4.0 * mix.mean(-1)) * weight

    stats = torch.stack(
      [gait.mean(), stable.mean(), overload.mean(), tau.abs().amax(), gate.mean(), *details]
    ).detach()
    return gait + self.stand * stable + self.load * overload, stats


__all__ = [
  "GROUPS",
  "LR_SCHEDULE",
  "OutputSpec61",
  "Jog61",
  "SWING_LIN",
  "SWING_QUAD",
  "SWING_TARGET_MAX",
  "actor_lr_for",
  "allocate_fields",
  "configure",
  "freeze_velocity_normalizer",
  "reset_table_61",
  "start_left_lift_clips",
  "yaw_from_quat",
  "yaw_from_rot",
]
