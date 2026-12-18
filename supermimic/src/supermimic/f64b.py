"""6.4b：基于 6.3b 大满贯架构升级的「腰踝双层软边界 + 低摩擦木地板课程 DR」前向慢跑（468D 接口）。

在完整继承 6.3b 已验证大满贯核心（10/10 PASS、全档 0 ms > 100 N·m、busI2 0.237–0.337、
全档 19%–25% 物理腾空、零静差跟速与笔直锁直）的基础上，精准补齐真机上机前最后两块拼图：
  1. 腰部 + 脚踝「目标 + 状态」双层轻度软边界惩罚（安全盒内严格 0 惩罚）：
     - 解决 6.3b 在真机对照审计中暴露的唯一短板：ankClip = 44%–71%、l_roll Clip = 8%–19%、
       combined v0.90 脚踝软墙 24.9%；
     - 双踝 Pitch 目标盒 [-0.42, +0.46] / 状态盒 [-0.38, +0.42]，双踝 Roll 目标盒 ±0.24 / 状态盒 ±0.21，
       惩罚 0.45·(e_tgt + 3·e_tgt²) + 1.5·e_q²；
     - 腰部 Roll 目标盒 ±0.21 / 状态盒 ±0.19，腰部 Pitch 目标盒 [-0.13, +0.55] / 状态盒 [-0.12, +0.50]，
       惩罚 0.60·(e_tgt + 4·e_tgt²) + 2.0·e_q²；
  2. 实验室木地板 + 磨损鞋底低摩擦课程 DR（同步接入 SimContext）：
     - configure(args) 将 foot_friction 范围下探至 (0.18, 1.10)，FootFrictionSpec.bind() 自动对齐归一化区间；
     - 按三阶段课程在回合 reset 时对 4 个足底碰撞体动态重采样滑动摩擦（并同比缩放扭转摩擦）：
       * Stage 0 (0–10k): [0.40, 1.10]
       * Stage 1 (10k–30k): 60% [0.45, 1.05] + 40% 木地板 [0.22, 0.45]
       * Stage 2 (30k–80k): 45% [0.45, 1.05] + 40% 木地板 [0.25, 0.45] + 15% 磨损极滑 [0.18, 0.25]
     - 支撑脚防滑惩罚 CONTACT_SLIP_STIFF 由 1.5 提至 2.5，抑制低摩擦地板蹬地打滑。
"""

from __future__ import annotations

from dataclasses import replace
import re

import torch

from supermimic.f46 import allocate_fields
from supermimic.f61 import (
  CONTACT_CLEARANCE,
  CONTACT_CLEAR_STIFF,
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
from supermimic.f63b import (
  AIR_STICK_CLEARANCE_63B,
  AIR_STICK_LIN_63B,
  AIR_STICK_QUAD_63B,
  AIR_TARGET_MAX_63B,
  AIR_TARGET_MIN_63B,
  BUS_HEAT_WEIGHT_63B,
  DRIFT_X_WEIGHT_63B,
  DRIFT_YAW_WEIGHT_63B,
  DRIFT_Y_WEIGHT_63B,
  FLIGHT_LIN_63B,
  FLIGHT_QUAD_63B,
  HIP_ROLL_LOAD_SCALE_63B,
  KNEE_PITCH_LOAD_SCALE_63B,
  LANDING_STIFF_63B,
  LANDING_VEL_THRESH_63B,
  LOAD_ACTIVE_THRESH_63B,
  LOAD_ACTIVE_WEIGHT_63B,
  LOAD_STAND_THRESH_63B,
  SWING_LIN_63B,
  SWING_QUAD_63B,
  SWING_TARGET_MAX_63B,
  TRACK_VX_WEIGHT_63B,
  Jog63b,
  build_leg_load_weights_63b,
)
from supermimic.jog60_data import balance

GROUPS = ("J64B",)

# 6.4b 实验室木地板 + 磨损鞋底低摩擦 DR 超参（同步更新 foot_friction 供 SimContext 归一化）
FOOT_FRIC_RANGE_64B = (0.18, 1.10)
FOOT_FRIC_NOMINAL_REF_64B = 0.60
FOOT_FRIC_SPIN_MIN_SCALE_64B = 0.25
CONTACT_SLIP_STIFF_64B = 2.5

# 6.4b 脚踝双层软边界（安全盒内严格 0 惩罚）
ANKLE_PITCH_TGT_BOX_64B = (-0.42, 0.46)
ANKLE_ROLL_TGT_BOX_64B = (-0.24, 0.24)
ANKLE_PITCH_Q_BOX_64B = (-0.38, 0.42)
ANKLE_ROLL_Q_BOX_64B = (-0.21, 0.21)
ANKLE_TGT_WEIGHT_64B = 0.45
ANKLE_TGT_QUAD_64B = 3.0
ANKLE_Q_WEIGHT_64B = 1.5

# 6.4b 腰部双层软边界（安全盒内严格 0 惩罚）
WAIST_ROLL_TGT_BOX_64B = (-0.21, 0.21)
WAIST_PITCH_TGT_BOX_64B = (-0.13, 0.55)
WAIST_ROLL_Q_BOX_64B = (-0.19, 0.19)
WAIST_PITCH_Q_BOX_64B = (-0.12, 0.50)
WAIST_TGT_WEIGHT_64B = 0.60
WAIST_TGT_QUAD_64B = 4.0
WAIST_Q_WEIGHT_64B = 2.0


def soft_box_excess(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
  """区间 [lo, hi] 内严格为 0，越界时返回正超限量。"""
  return (lo - x).relu() + (x - hi).relu()


def compute_soft_limit_penalties_64b(
  target_all: torch.Tensor,
  q_after: torch.Tensor,
  ankle_pitch_idx: torch.Tensor,
  ankle_roll_idx: torch.Tensor,
  waist_pitch_idx: int,
  waist_roll_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """计算脚踝与腰部双层（策略输出目标 + 预测关节角）轻度软边界惩罚。"""
  # 1. 脚踝（左右 Pitch + 左右 Roll 共 4 轴）
  e_ap_tgt = soft_box_excess(target_all[:, ankle_pitch_idx], *ANKLE_PITCH_TGT_BOX_64B)
  e_ar_tgt = soft_box_excess(target_all[:, ankle_roll_idx], *ANKLE_ROLL_TGT_BOX_64B)
  e_ank_tgt = torch.cat([e_ap_tgt, e_ar_tgt], dim=-1)

  e_ap_q = soft_box_excess(q_after[:, ankle_pitch_idx], *ANKLE_PITCH_Q_BOX_64B)
  e_ar_q = soft_box_excess(q_after[:, ankle_roll_idx], *ANKLE_ROLL_Q_BOX_64B)
  e_ank_q = torch.cat([e_ap_q, e_ar_q], dim=-1)

  soft_ankle = (
    ANKLE_TGT_WEIGHT_64B * (e_ank_tgt + ANKLE_TGT_QUAD_64B * e_ank_tgt.square())
    + ANKLE_Q_WEIGHT_64B * e_ank_q.square()
  ).sum(-1)

  # 2. 腰部（Roll + Pitch 共 2 轴）
  e_wr_tgt = soft_box_excess(target_all[:, waist_roll_idx], *WAIST_ROLL_TGT_BOX_64B)
  e_wp_tgt = soft_box_excess(target_all[:, waist_pitch_idx], *WAIST_PITCH_TGT_BOX_64B)
  e_w_tgt = torch.stack([e_wr_tgt, e_wp_tgt], dim=-1)

  e_wr_q = soft_box_excess(q_after[:, waist_roll_idx], *WAIST_ROLL_Q_BOX_64B)
  e_wp_q = soft_box_excess(q_after[:, waist_pitch_idx], *WAIST_PITCH_Q_BOX_64B)
  e_w_q = torch.stack([e_wr_q, e_wp_q], dim=-1)

  soft_waist = (
    WAIST_TGT_WEIGHT_64B * (e_w_tgt + WAIST_TGT_QUAD_64B * e_w_tgt.square())
    + WAIST_Q_WEIGHT_64B * e_w_q.square()
  ).sum(-1)
  return soft_ankle, soft_waist


def sample_foot_friction_64b(n: int, stage: int, device: torch.device | str) -> torch.Tensor:
  """按三阶段低摩擦课程为 n 个环境采样足底滑动摩擦系数 mu ∈ [0.18, 1.10]。"""
  u = torch.rand(n, device=device)
  v = torch.rand(n, device=device)
  if stage <= 0:
    # Stage 0 (0–10k): 常规摩擦 [0.40, 1.10] 稳步建立腾空步态
    return 0.40 + 0.70 * v
  if stage == 1:
    # Stage 1 (10k–30k): 60% 常规 [0.45, 1.05] + 40% 木地板 [0.22, 0.45]
    normal = 0.45 + 0.60 * v
    wood = 0.22 + 0.23 * v
    return torch.where(u < 0.60, normal, wood)
  # Stage 2 (30k–80k): 45% 常规 [0.45, 1.05] + 40% 木地板 [0.25, 0.45] + 15% 磨损极滑 [0.18, 0.25]
  normal = 0.45 + 0.60 * v
  wood = 0.25 + 0.20 * v
  worn = 0.18 + 0.07 * v
  return torch.where(u < 0.45, normal, torch.where(u < 0.85, wood, worn))


def _resolve_foot_geom_ids(env) -> list[int]:
  """解析 foot_friction 事件对应的全部足底碰撞体全局 MuJoCo geom ID。"""
  event_cfg = env.cfg.events.get("foot_friction")
  if event_cfg is None:
    raise RuntimeError("6.4b requires 'foot_friction' event on env.cfg.events")
  asset_cfg = event_cfg.params["asset_cfg"]
  asset = env.scene[asset_cfg.name]
  pattern = asset_cfg.geom_names
  if isinstance(pattern, str):
    pat = re.compile(pattern)
    matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
  elif isinstance(pattern, (list, tuple)) and pattern:
    name_set = set(pattern)
    matches = [i for i, name in enumerate(asset.geom_names) if name in name_set]
  else:
    raise ValueError(f"6.4b: 'foot_friction' has empty geom_names: {pattern!r}")
  if not matches:
    raise ValueError(f"6.4b: no geoms in '{asset_cfg.name}' match {pattern!r}")
  return [int(asset.indexing.geom_ids[i].item()) for i in matches]


def configure(args) -> None:
  """配置 6.4b 从 0 训练参数：标准 3 维速度任务（run_mode=False）+ 脚部低摩擦范围 (0.18, 1.10)。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f64b_group not in GROUPS:
    raise ValueError(f"F1 6.4b requires group {GROUPS}, got {cfg.f64b_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 64, 65)]
  earlier += [
    getattr(cfg, "f61b_group", ""),
    getattr(cfg, "f62b_group", ""),
    getattr(cfg, "f63b_group", ""),
    getattr(cfg, "f65b_group", ""),
  ]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.4b is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.4b requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f64b_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=False)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  # 下探 foot_friction 范围至 (0.18, 1.10)，FootFrictionSpec.bind() 自动同步 SimContext 归一化区间
  if "foot_friction" in args.env.events:
    args.env.events["foot_friction"].params["ranges"] = FOOT_FRIC_RANGE_64B
  args.env.events["f64b"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog64b(Jog63b):
  """6.4b 前向慢跑钩子：6.3b 大满贯核心 + 腰踝双层软边界 + 木地板磨损低摩擦课程 DR。"""

  log_tag = "[6.4b]"
  gait_metric_names = (
    "gait_contact",
    "gait_flight",
    "gait_landing",
    "gait_drift",
    "ref_air_ratio",
    "pred_air_ratio",
    "soft_lim_ankle",
    "soft_lim_waist",
  )

  def __init__(self, runner, actor) -> None:
    super().__init__(runner, actor)
    env = runner.env.unwrapped
    dev = env.device
    joint_names = list(env.scene["robot"].joint_names)
    ankle_pitch = [i for i, n in enumerate(joint_names) if n.endswith("_ankle_pitch_joint")]
    ankle_roll = [i for i, n in enumerate(joint_names) if n.endswith("_ankle_roll_joint")]
    assert len(ankle_pitch) == 2 and len(ankle_roll) == 2
    self.ankle_pitch_idx = torch.tensor(ankle_pitch, dtype=torch.long, device=dev)
    self.ankle_roll_idx = torch.tensor(ankle_roll, dtype=torch.long, device=dev)

    # 解析 4 个足底碰撞 geom 的全局 ID，并备份扭转摩擦基线用于低摩擦课程同比缩放
    foot_geom_ids = _resolve_foot_geom_ids(env)
    self.foot_geoms = torch.tensor(foot_geom_ids, dtype=torch.long, device=dev)
    if self.model.geom_friction.shape[0] != env.num_envs:
      raise RuntimeError(
        f"6.4b requires per-env geom_friction, got shape {tuple(self.model.geom_friction.shape)}"
      )
    self.fric_spin_base = self.model.geom_friction[:, self.foot_geoms, 1].clone()
    # 初始化阶段先用 Stage 0 ([0.40, 1.10]) 覆盖 startup 的均匀分布，让早期步态平稳建立
    self._apply_foot_friction(torch.ones(env.num_envs, dtype=torch.bool, device=dev), stage=0)
    print(
      f"{self.log_tag} foot_geoms={foot_geom_ids}, fric_range={FOOT_FRIC_RANGE_64B}, "
      f"slip_stiff={CONTACT_SLIP_STIFF_64B}, soft_box(ankle/waist)=ON",
      flush=True,
    )

  def _apply_foot_friction(self, done: torch.Tensor, stage: int) -> None:
    """按课程阶段为回合结束的环境重采样足底滑动与扭转摩擦（4 足底 geom 共享同值，自动同步 SimContext）。"""
    mask = done.bool().view(-1, 1)
    if not mask.any():
      return
    cur = self.model.geom_friction[:, self.foot_geoms, 0]
    cur_spin = self.model.geom_friction[:, self.foot_geoms, 1]
    mu_new = sample_foot_friction_64b(cur.shape[0], stage, cur.device)[:, None].expand_as(cur)
    updated = torch.where(mask, mu_new, cur)
    self.model.geom_friction[:, self.foot_geoms, 0] = updated
    spin_scale = (mu_new / FOOT_FRIC_NOMINAL_REF_64B).clamp(min=FOOT_FRIC_SPIN_MIN_SCALE_64B)
    self.model.geom_friction[:, self.foot_geoms, 1] = torch.where(
      mask, self.fric_spin_base * spin_scale, cur_spin
    )

  def reset(self, done: torch.Tensor) -> None:
    super().reset(done)
    self._apply_foot_friction(done, stage=max(self.stage, 0))

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 加强防滑（2.5，适配低摩擦木地板）+ 单支撑摆动脚提膝离地
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF_64B * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_63B)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_63B * swing_err + SWING_QUAD_63B * swing_err.square())
    contact = contact + swing

    # 2. 完整继承 6.3b 护机甜点腾空（13–17 mm）+ 参考 air 帧单脚 < 6 mm 防擦地
    target = self.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_63B, AIR_TARGET_MAX_63B)
    min_h = height.amin(-1)
    air_err = (target - min_h).relu()
    stick_err = (AIR_STICK_CLEARANCE_63B - height).relu()
    stick_pen = (AIR_STICK_LIN_63B * stick_err + AIR_STICK_QUAD_63B * stick_err.square()).sum(-1)
    flight = air * (FLIGHT_LIN_63B * air_err + FLIGHT_QUAD_63B * air_err.square() + stick_pen)

    # 3. 落地缓冲（与 6.3b 一致）
    landing = (
      LANDING_STIFF_63B
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_63B).relu().square()).sum(-1)
    )

    # 4. 笔直锁直与零静差局部前向跟速（与 6.3b 一致）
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

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    gate = self.gate[frames]

    # 1. 站稳项 S（与 6.3b 一致）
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

    # 2. 步态项（6.3b 甜点腾空 + 2.5 支撑防滑）
    gait, details = self.gait_penalty(frames, body, reference, after, toe, heel)

    # 3. 6.3b 电气护机负载项 L（双侧 hip_roll 1.40x + knee_pitch 1.45x + bus_heat 1.05）
    gains = self.ctx.mean + ctx * self.ctx.scale
    target_all = self.dyn.proc(executed)
    target_legs = target_all[:, self.legs].clamp(self.bounds[:, 0], self.bounds[:, 1])
    tau = self.kp * gains[:, self.kcol] * (target_legs - q[:, self.legs])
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
    bus_heat = self.bus_heat_weight * rel_tau.square().mean(-1)
    overload = (8.0 * mix.amax(-1) + 4.0 * mix.mean(-1)) * weight + bus_heat

    # 4. 6.4b 新增：腰部 + 脚踝双层轻度软边界惩罚（安全盒内严格为 0）
    soft_ankle, soft_waist = compute_soft_limit_penalties_64b(
      target_all,
      after,
      self.ankle_pitch_idx,
      self.ankle_roll_idx,
      self.waist,
      self.waist_roll,
    )

    stats = torch.stack(
      [
        gait.mean(),
        stable.mean(),
        overload.mean(),
        tau.abs().amax(),
        gate.mean(),
        *details,
        soft_ankle.mean(),
        soft_waist.mean(),
      ]
    ).detach()
    total = gait + self.stand * stable + self.load * overload + soft_ankle + soft_waist
    return total, stats


__all__ = [
  "ANKLE_PITCH_Q_BOX_64B",
  "ANKLE_PITCH_TGT_BOX_64B",
  "ANKLE_Q_WEIGHT_64B",
  "ANKLE_ROLL_Q_BOX_64B",
  "ANKLE_ROLL_TGT_BOX_64B",
  "ANKLE_TGT_QUAD_64B",
  "ANKLE_TGT_WEIGHT_64B",
  "CONTACT_SLIP_STIFF_64B",
  "FOOT_FRIC_NOMINAL_REF_64B",
  "FOOT_FRIC_RANGE_64B",
  "FOOT_FRIC_SPIN_MIN_SCALE_64B",
  "GROUPS",
  "LR_SCHEDULE",
  "OutputSpec62",
  "PROFILE_NAMES",
  "PROFILE_WEIGHTS",
  "STAGE_CFG_62",
  "STAGE_PHASE_RATIOS",
  "WAIST_PITCH_Q_BOX_64B",
  "WAIST_PITCH_TGT_BOX_64B",
  "WAIST_Q_WEIGHT_64B",
  "WAIST_ROLL_Q_BOX_64B",
  "WAIST_ROLL_TGT_BOX_64B",
  "WAIST_TGT_QUAD_64B",
  "WAIST_TGT_WEIGHT_64B",
  "Jog64b",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights_63b",
  "compute_soft_limit_penalties_64b",
  "configure",
  "freeze_velocity_normalizer_61b",
  "labels_61b",
  "reset_table_61b",
  "sample_foot_friction_64b",
  "soft_box_excess",
]
