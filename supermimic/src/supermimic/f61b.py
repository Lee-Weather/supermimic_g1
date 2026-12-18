"""6.1b：从 0 训练 0.6–0.9 m/s 前向高腾空慢跑（标准 3 维 / 468D 速度接口）。

设计要点：
  1. 标准 3 维速度命令 [vx, 0, 0]（468 -> 29，可直上真机部署，也可与 6.1 原地踏步合成 469D 路由 ONNX）；
  2. 冻结 velocity 归一化器（mean=0, std=1），避免训练期 vy=wz=0 导致零方差坍缩；
  3. 按 profile (8 档定速/变速) × phase (4 阶段) 联合分层重采样，重点覆盖 0.80 m/s 与起停变速；
  4. 步态奖励复用 6.1 高腾空 flight（目标上限 20 mm）与宽松支撑/落地，漂移项改为直线慢跑定制：
     强锁侧漂 Δy² 与偏航 Δyaw²、温和前向跟位 Δx² 与局部前向跟速 (v_body_x - cmd_vx)²；
  5. 沿用 6.1 从 0 初始化、300 步探索预热、80k 四段原地学习率与 104D 对称双踝三阶段课程。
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
  FLIGHT_LIN,
  FLIGHT_QUAD,
  LR_SCHEDULE,
  STAGE_CFG,
  STAGE_STEPS,
  SMOKE_WARMUP_STEPS,
  WARMUP_STEPS,
  Jog61,
  OutputSpec61,
  actor_lr_for,
  freeze_velocity_normalizer,
  yaw_from_quat,
  yaw_from_rot,
)
from supermimic.jog60_data import balance

GROUPS = ("J61B",)

# 6.1b 前向慢跑专属奖励超参（对齐 jog_forward_v0.3 16.3–17.5 mm 腾空净空；
# 结合 6.1 实测反馈：flight 略收至 60/2400 以控扭矩，防侧漂/防偏航与跟速同步放大 ~3× 杜绝右偏）
AIR_TARGET_MAX_61B = 0.020
FLIGHT_LIN_61B = 60.0
FLIGHT_QUAD_61B = 2400.0
SWING_TARGET_MAX_61B = 0.045
SWING_LIN_61B = 15.0
SWING_QUAD_61B = 300.0
DRIFT_X_WEIGHT = 0.45
DRIFT_Y_WEIGHT = 1.80
DRIFT_YAW_WEIGHT = 2.40
TRACK_VX_WEIGHT = 1.00

# jog_forward_v0.3 的 8 档速度 profile 编号与采样配比（重点倾斜 0.80 m/s 定速与变速）
# 0:v60, 1:v70, 2:v80, 3:v90, 4:up, 5:down, 6:mix, 7:fine
PROFILE_NAMES = ("v60", "v70", "v80", "v90", "up", "down", "mix", "fine")
PROFILE_WEIGHTS = (0.08, 0.12, 0.30, 0.12, 0.08, 0.08, 0.11, 0.11)

# 三阶段 [站立, 起跑, 持续慢跑/变速, 停跑] 目标重采样占比
STAGE_PHASE_RATIOS = (
  (0.12, 0.16, 0.56, 0.16),
  (0.10, 0.12, 0.66, 0.12),
  (0.15, 0.20, 0.45, 0.20),
)


def configure(args) -> None:
  """配置 6.1b 从 0 训练参数：标准 3 维速度任务（run_mode=False，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f61b_group not in GROUPS:
    raise ValueError(f"F1 6.1b requires group {GROUPS}, got {cfg.f61b_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 64, 65)]
  earlier += [getattr(cfg, "f62b_group", ""), getattr(cfg, "f63b_group", ""), getattr(cfg, "f64b_group", ""), getattr(cfg, "f65b_group", "")]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.1b is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.1b requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f61b_seed
  # 标准 3 维速度任务，关闭随机噪声（由 jog_labels.npz 提供精确逐帧 [vx, 0, 0]）
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=False)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f61b"] = EventTermCfg(mode="startup", func=allocate_fields)


def labels_61b(path: Path, motion):
  """加载 jog_forward_v0.3/packed/jog_labels.npz 并挂载 3 维 [vx, 0, 0] 命令表。"""
  import numpy as np

  dev = motion.motion_ends.device
  with np.load(path / "jog_labels.npz") as d:
    if d["names"].tolist() != list(motion.motion_names) or not np.array_equal(
      d["ends"], motion.motion_ends.cpu().numpy()
    ):
      raise ValueError("6.1b labels do not match packed motion order")
    phase, profile, support, gate, vx = [
      torch.as_tensor(d[k], device=dev)
      for k in ("phase", "profile", "support", "gate", "vx")
    ]
  n = len(motion.root_pos_w)
  if (
    phase.shape != (n,)
    or profile.shape != (n,)
    or support.shape != (n, 2)
    or gate.shape != (n,)
    or vx.shape != (n,)
  ):
    raise ValueError("Invalid 6.1b jog labels")
  # 构造 3 维命令 [vx, 0, 0]（468D 接口），静止段严格置零
  commands = torch.zeros(n, 3, device=dev, dtype=torch.float32)
  commands[:, 0] = vx.float()
  commands[phase == 0] = 0.0
  motion.jog_commands = commands
  motion.f45_still = phase == 0
  return phase.long(), profile.long(), support.bool(), gate.float(), commands[:, 0]


def reset_table_61b(phase: torch.Tensor, profile: torch.Tensor, bins: int, motion_ends: torch.Tensor):
  """构建按 profile(0..7) × phase(0..3) 联合分层的 32 组安全重置表。"""
  idx = torch.arange(bins + 1, device=phase.device) * (len(phase) - 2) // bins
  lo, hi = idx[:-1], idx[1:] - 1
  clip = torch.searchsorted(motion_ends, lo, right=True)
  # 严格排除跨片段、跨阶段、跨 profile 或距片段末尾不足 0.4 s 的 bin
  valid = (
    (phase[lo] == phase[hi])
    & (profile[lo] == profile[hi])
    & (hi + 20 < motion_ends[clip])
  )
  num_profiles = len(PROFILE_NAMES)
  prof_ids = torch.arange(num_profiles, device=phase.device)
  phase_ids = torch.arange(4, device=phase.device)
  group = (
    ((profile[lo, None] == prof_ids) & valid[:, None])[:, :, None]
    & (phase[lo, None, None] == phase_ids)
  )
  if not group.any(0).all():
    missing = torch.nonzero(~group.any(0), as_tuple=False).tolist()
    raise ValueError(f"Missing valid reset bins for (profile, phase): {missing}")

  prof_share = phase.new_tensor(PROFILE_WEIGHTS, dtype=torch.float32)
  prof_share = prof_share / prof_share.sum()
  targets = []
  for ratios in STAGE_PHASE_RATIOS:
    phase_share = prof_share.new_tensor(ratios)
    targets.append((prof_share[:, None] * phase_share[None, :]).flatten())
  return group.flatten(1).float(), torch.stack(targets), phase[lo]


def freeze_velocity_normalizer_61b(actor) -> None:
  """冻结 3 维 velocity 归一化器（mean=0, std=1），防止 vy=wz=0 导致方差坍缩。"""
  freeze_velocity_normalizer(actor)
  actor._freeze_velocity_norm = True


class Jog61b(Jog61):
  """6.1b 前向慢跑训练钩子：复用 6.1 课程/学习率/负载框架，适配 3 维速度与直线慢跑奖励。"""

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
    leg, waist, ankle = STAGE_CFG[0]["legs"], STAGE_CFG[0]["waist"], STAGE_CFG[0]["ankle"]
    self.nominal_prob = STAGE_CFG[0]["nominal"]
    self.combo_prob = STAGE_CFG[0]["combo"]
    self.ankle_limit = ankle
    self.leg_levels = self.spec.raw.new_tensor(leg)
    self.waist_levels = self.spec.raw.new_tensor(waist)
    print(
      "[6.1b] reset counts = stand/start/jog/stop, 468 -> 29 (vx,0,0), warmup",
      self.warmup_steps,
      "lr0",
      self.current_lr,
      flush=True,
    )

  def curriculum(self, step: int) -> None:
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
      "[6.1b] curriculum",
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
      print(f"[6.1b] actor_lr -> {target:.2e} at step {step}", flush=True)

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 防水平滑移 + 单支撑摆动脚防粘地（防止退化为贴地快走）
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_61B)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_61B * swing_err + SWING_QUAD_61B * swing_err.square())
    contact = contact + swing

    # 2. 换脚腾空强激励（目标对齐 jog_forward_v0.3 的 16.3–17.5 mm 净空）
    target = self.ref_height[frames].amin(-1).clamp(0.0, AIR_TARGET_MAX_61B)
    air_err = (target - height.amin(-1)).relu()
    flight = air * (FLIGHT_LIN_61B * air_err + FLIGHT_QUAD_61B * air_err.square())

    # 3. 落地向下足速冲击抑制
    landing = 0.025 * ((height < 0.025) * (-foot_v[..., 2] - 0.45).relu().square()).sum(-1)

    # 4. 直线慢跑专属漂移与跟速：强锁侧偏 y 与偏航 yaw，温和跟 x，局部前向速度跟 cmd_vx
    dx = pos[:, 0, 0] - reference[0][:, 0, 0]
    dy = pos[:, 0, 1] - reference[0][:, 0, 1]
    # rot[:, 0] 为世界系下的骨盆旋转矩阵 R_wb，第 0 列为骨盆局部前向单位轴
    v_body_x = (rot[:, 0, :, 0] * vel[:, 0]).sum(-1)
    vx_err = v_body_x - self.cmd_vx[frames]
    drift = (
      DRIFT_X_WEIGHT * dx.square()
      + DRIFT_Y_WEIGHT * dy.square()
      + DRIFT_YAW_WEIGHT * self._yaw_error(rot, reference).square()
      + TRACK_VX_WEIGHT * vx_err.square()
    )

    terms = tuple(active * value for value in (contact, flight, landing, drift))
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details


__all__ = [
  "AIR_TARGET_MAX_61B",
  "FLIGHT_LIN_61B",
  "FLIGHT_QUAD_61B",
  "GROUPS",
  "LR_SCHEDULE",
  "OutputSpec61",
  "PROFILE_NAMES",
  "PROFILE_WEIGHTS",
  "STAGE_PHASE_RATIOS",
  "Jog61b",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "configure",
  "freeze_velocity_normalizer_61b",
  "labels_61b",
  "reset_table_61b",
  "yaw_from_quat",
  "yaw_from_rot",
]
