"""6.5：腾空硬指标原地小跑（目标 1 kHz 物理双脚离地腾空 12%–20% + 零单脚定身 + 全压测 PASS，469D 接口）。

基于 6.1–6.4 四版原地实证坐标的精准重构：
  - 数据源回归实锤能打通 1 kHz 物理腾空的 datasets/jog_inplace_v0.2（4 帧 80 ms / 20.3% 参考腾空），
    避免 v0.3（3 帧 60 ms / 11 mm）在 50 Hz -> 1 kHz 鞋底接触阻尼衰减后跌回 0% 踏步；
  - 腾空硬指标驱动：AIR 目标 15–20 mm、FLIGHT = 135/4800、参考 air 帧单脚 < 8 mm 防擦地硬罚（55/2600），
    SWING = 26/520（上限 43 mm，兼顾提腿势能与远离 ankle_fk_oob）；保持默认摩擦与防滑权重（1.5），不扼杀蹬地；
  - 根治 6.3-80k 单脚定身 & 6.4 慢偏航：DRIFT_VXY = 1.2（保留换脚水平动能）、DRIFT_XY = 2.4、DRIFT_YAW = 3.5；
  - 守住电气与硬件红线：L_active = 0.68× (88.4 N·m) / 权 1.0、双侧 hip_roll 1.40× + knee_pitch 1.35×、
    温和 bus_heat = 0.45（不窒息起跳推力）、外加宽盒极轻脚踝/腰部防越表软护栏（安全盒内严格 0 惩罚）。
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
from supermimic.f64b import soft_box_excess
from supermimic.jog60_data import balance

GROUPS = ("J65",)

# 6.5 腾空硬指标超参（留足 50 Hz -> 1 kHz 鞋底接触衰减余量，锁定 12%–20% 真实物理离地腾空）
AIR_TARGET_MIN_65 = 0.015
AIR_TARGET_MAX_65 = 0.020
FLIGHT_LIN_65 = 135.0
FLIGHT_QUAD_65 = 4800.0
AIR_STICK_CLEARANCE_65 = 0.008
AIR_STICK_LIN_65 = 55.0
AIR_STICK_QUAD_65 = 2600.0
SWING_TARGET_MAX_65 = 0.043
SWING_LIN_65 = 26.0
SWING_QUAD_65 = 520.0
LANDING_STIFF_65 = 0.06
LANDING_VEL_THRESH_65 = 0.38

# 6.5 防单脚定身 + 强锁偏航（v_xy=1.2 彻底杜绝 6.3-80k 单脚定身，yaw=3.5 治好 6.4 慢偏航）
DRIFT_XY_WEIGHT_65 = 2.4
DRIFT_YAW_WEIGHT_65 = 3.5
DRIFT_VXY_WEIGHT_65 = 1.2

# 6.5 电气护机红线（释放蹬地起跳推力，同时压住双侧 hip_roll + knee_pitch 峰值）
LOAD_STAND_THRESH_65 = 0.65
LOAD_ACTIVE_THRESH_65 = 0.68
LOAD_ACTIVE_WEIGHT_65 = 1.0
HIP_ROLL_LOAD_SCALE_65 = 1.40
KNEE_PITCH_LOAD_SCALE_65 = 1.35
BUS_HEAT_WEIGHT_65 = 0.45

# 6.5 宽盒极轻脚踝/腰部防 OOB 软护栏（比 6.4b 更宽更轻：绝不压制蹬地跖屈，仅防甩进 ankle_fk_oob）
ANKLE_PITCH_TGT_BOX_65 = (-0.44, 0.48)
ANKLE_ROLL_TGT_BOX_65 = (-0.26, 0.26)
ANKLE_PITCH_Q_BOX_65 = (-0.41, 0.45)
ANKLE_ROLL_Q_BOX_65 = (-0.23, 0.23)
ANKLE_TGT_WEIGHT_65 = 0.25
ANKLE_TGT_QUAD_65 = 3.0
ANKLE_Q_WEIGHT_65 = 1.0

WAIST_ROLL_TGT_BOX_65 = (-0.22, 0.22)
WAIST_PITCH_TGT_BOX_65 = (-0.14, 0.58)
WAIST_ROLL_Q_BOX_65 = (-0.20, 0.20)
WAIST_PITCH_Q_BOX_65 = (-0.13, 0.52)
WAIST_TGT_WEIGHT_65 = 0.35
WAIST_TGT_QUAD_65 = 4.0
WAIST_Q_WEIGHT_65 = 1.2


def compute_soft_guard_65(
  target_all: torch.Tensor,
  q_after: torch.Tensor,
  ankle_pitch_idx: torch.Tensor,
  ankle_roll_idx: torch.Tensor,
  waist_pitch_idx: int,
  waist_roll_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """6.5 宽盒极轻防 OOB 软护栏（正常蹬地区间严格 0 惩罚，仅抑制接近硬件限位的极端越界）。"""
  e_ap_tgt = soft_box_excess(target_all[:, ankle_pitch_idx], *ANKLE_PITCH_TGT_BOX_65)
  e_ar_tgt = soft_box_excess(target_all[:, ankle_roll_idx], *ANKLE_ROLL_TGT_BOX_65)
  e_ank_tgt = torch.cat([e_ap_tgt, e_ar_tgt], dim=-1)

  e_ap_q = soft_box_excess(q_after[:, ankle_pitch_idx], *ANKLE_PITCH_Q_BOX_65)
  e_ar_q = soft_box_excess(q_after[:, ankle_roll_idx], *ANKLE_ROLL_Q_BOX_65)
  e_ank_q = torch.cat([e_ap_q, e_ar_q], dim=-1)

  soft_ankle = (
    ANKLE_TGT_WEIGHT_65 * (e_ank_tgt + ANKLE_TGT_QUAD_65 * e_ank_tgt.square())
    + ANKLE_Q_WEIGHT_65 * e_ank_q.square()
  ).sum(-1)

  e_wr_tgt = soft_box_excess(target_all[:, waist_roll_idx], *WAIST_ROLL_TGT_BOX_65)
  e_wp_tgt = soft_box_excess(target_all[:, waist_pitch_idx], *WAIST_PITCH_TGT_BOX_65)
  e_w_tgt = torch.stack([e_wr_tgt, e_wp_tgt], dim=-1)

  e_wr_q = soft_box_excess(q_after[:, waist_roll_idx], *WAIST_ROLL_Q_BOX_65)
  e_wp_q = soft_box_excess(q_after[:, waist_pitch_idx], *WAIST_PITCH_Q_BOX_65)
  e_w_q = torch.stack([e_wr_q, e_wp_q], dim=-1)

  soft_waist = (
    WAIST_TGT_WEIGHT_65 * (e_w_tgt + WAIST_TGT_QUAD_65 * e_w_tgt.square())
    + WAIST_Q_WEIGHT_65 * e_w_q.square()
  ).sum(-1)
  return soft_ankle, soft_waist


def configure(args) -> None:
  """配置 6.5 从 0 训练参数：4 维原地腾空小跑任务（run_mode=True，无命令噪声）。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f65_group not in GROUPS:
    raise ValueError(f"F1 6.5 requires group {GROUPS}, got {cfg.f65_group!r}")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 64)]
  earlier += [
    getattr(cfg, "f61b_group", ""),
    getattr(cfg, "f62b_group", ""),
    getattr(cfg, "f63b_group", ""),
    getattr(cfg, "f64b_group", ""),
    getattr(cfg, "f65b_group", ""),
  ]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.5 is trained from scratch and cannot combine with earlier runs")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.5 requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f65_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=True)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f65"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog65(Jog62):
  """6.5 原地腾空硬指标小跑钩子：强腾空+防擦地 + 防单脚定身 + 双髋Roll/双膝压峰 + 宽盒轻踝护栏。"""

  load_stand_thresh = LOAD_STAND_THRESH_65
  load_active_thresh = LOAD_ACTIVE_THRESH_65
  load_active_weight = LOAD_ACTIVE_WEIGHT_65
  hip_roll_load_scale = HIP_ROLL_LOAD_SCALE_65
  knee_pitch_load_scale = KNEE_PITCH_LOAD_SCALE_65
  bus_heat_weight = BUS_HEAT_WEIGHT_65
  log_tag = "[6.5]"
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
    self.leg_load_weights = build_leg_load_weights_63b(
      joint_names,
      self.legs,
      self.hip_roll_load_scale,
      self.knee_pitch_load_scale,
    )
    ankle_pitch = [i for i, n in enumerate(joint_names) if n.endswith("_ankle_pitch_joint")]
    ankle_roll = [i for i, n in enumerate(joint_names) if n.endswith("_ankle_roll_joint")]
    assert len(ankle_pitch) == 2 and len(ankle_roll) == 2
    self.ankle_pitch_idx = torch.tensor(ankle_pitch, dtype=torch.long, device=dev)
    self.ankle_roll_idx = torch.tensor(ankle_roll, dtype=torch.long, device=dev)

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)

    # 1. 支撑脚防抬离 + 默认防滑 (1.5) + 单支撑摆动脚提膝（43 mm 上限兼顾起跳势能与零 OOB）
    contact = (
      support
      * (
        CONTACT_CLEAR_STIFF * (height - CONTACT_CLEARANCE).relu().square()
        + CONTACT_SLIP_STIFF * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    single_stance = support.sum(-1) == 1
    swing_mask = (~support) & single_stance[:, None]
    ref_swing = (self.ref_height[frames] * swing_mask).sum(-1).clamp(0.0, SWING_TARGET_MAX_65)
    pred_swing = (height * swing_mask).sum(-1)
    swing_err = (ref_swing - pred_swing).relu()
    swing = single_stance * (SWING_LIN_65 * swing_err + SWING_QUAD_65 * swing_err.square())
    contact = contact + swing

    # 2. 硬指标双脚腾空（15–20 mm）+ 参考 air 帧单脚 < 8 mm 防擦地硬罚
    target = self.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_65, AIR_TARGET_MAX_65)
    min_h = height.amin(-1)
    air_err = (target - min_h).relu()
    stick_err = (AIR_STICK_CLEARANCE_65 - height).relu()
    stick_pen = (AIR_STICK_LIN_65 * stick_err + AIR_STICK_QUAD_65 * stick_err.square()).sum(-1)
    flight = air * (FLIGHT_LIN_65 * air_err + FLIGHT_QUAD_65 * air_err.square() + stick_pen)

    # 3. 落地缓冲（抑制着地瞬间膝踝冲击）
    landing = (
      LANDING_STIFF_65
      * ((height < 0.025) * (-foot_v[..., 2] - LANDING_VEL_THRESH_65).relu().square()).sum(-1)
    )

    # 4. 锁漂防偏航且绝不抽干换脚动能（v_xy=1.2 杜绝单脚定身，yaw=3.5 锁直朝向）
    drift_xy = DRIFT_XY_WEIGHT_65 * (pos[:, 0, :2] - reference[0][:, 0, :2]).square().sum(-1)
    drift_yaw = DRIFT_YAW_WEIGHT_65 * self._yaw_error(rot, reference).square()
    drift_vxy = DRIFT_VXY_WEIGHT_65 * vel[:, 0, :2].square().sum(-1)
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

    # 2. 步态项（强腾空 + 防擦地 + 零定身锁漂）
    gait, details = self.gait_penalty(frames, body, reference, after, toe, heel)

    # 3. 负载项 L（双侧 hip_roll 1.40x + knee_pitch 1.35x + 温和 bus_heat 0.45）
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

    # 4. 宽盒极轻脚踝/腰部防 OOB 软护栏（正常蹬地发力区为 0）
    soft_ankle, soft_waist = compute_soft_guard_65(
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
  "AIR_STICK_CLEARANCE_65",
  "AIR_STICK_LIN_65",
  "AIR_STICK_QUAD_65",
  "AIR_TARGET_MAX_65",
  "AIR_TARGET_MIN_65",
  "ANKLE_PITCH_Q_BOX_65",
  "ANKLE_PITCH_TGT_BOX_65",
  "ANKLE_Q_WEIGHT_65",
  "ANKLE_ROLL_Q_BOX_65",
  "ANKLE_ROLL_TGT_BOX_65",
  "ANKLE_TGT_QUAD_65",
  "ANKLE_TGT_WEIGHT_65",
  "BUS_HEAT_WEIGHT_65",
  "DRIFT_VXY_WEIGHT_65",
  "DRIFT_XY_WEIGHT_65",
  "DRIFT_YAW_WEIGHT_65",
  "FLIGHT_LIN_65",
  "FLIGHT_QUAD_65",
  "GROUPS",
  "HIP_ROLL_LOAD_SCALE_65",
  "KNEE_PITCH_LOAD_SCALE_65",
  "LANDING_STIFF_65",
  "LANDING_VEL_THRESH_65",
  "LOAD_ACTIVE_THRESH_65",
  "LOAD_ACTIVE_WEIGHT_65",
  "LOAD_STAND_THRESH_65",
  "LR_SCHEDULE",
  "OutputSpec62",
  "STAGE_CFG_62",
  "SWING_LIN_65",
  "SWING_QUAD_65",
  "SWING_TARGET_MAX_65",
  "WAIST_PITCH_Q_BOX_65",
  "WAIST_PITCH_TGT_BOX_65",
  "WAIST_Q_WEIGHT_65",
  "WAIST_ROLL_Q_BOX_65",
  "WAIST_ROLL_TGT_BOX_65",
  "WAIST_TGT_QUAD_65",
  "WAIST_TGT_WEIGHT_65",
  "Jog65",
  "actor_lr_for",
  "allocate_fields",
  "balance",
  "build_leg_load_weights_63b",
  "compute_soft_guard_65",
  "configure",
  "freeze_velocity_normalizer",
  "reset_table_61",
  "start_left_lift_clips",
  "yaw_from_quat",
  "yaw_from_rot",
]
