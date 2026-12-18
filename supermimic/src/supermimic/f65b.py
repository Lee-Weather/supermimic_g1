"""6.5b：基于 6.3b (80k) 大满贯父模型无损热启的 30k 温和腰踝软边界微调（468D 接口）。

精准吸取 6.4b 冷启动退化教训与 6.3b 木地板正面 PK 实证结论：
  1. 6.3b (80k) 已经自带 14/15 大满贯（含低摩擦木地板 μ=0.35 / μ=0.25 全 82 s 起停及 μ=0.30+combined 全部 PASS、
     全档 0 ms > 100 N·m、19%–26% 100% 连续腾空），无需改写地板摩擦与防滑权重（保持默认 (0.3, 1.2) 与 1.5）；
  2. 6.4b 退化的根因是在从 0 冷启动阶段施加过紧脚踝边界 [-0.42,+0.46] + 防滑 2.5，扼杀了前向推进建立；
  3. 6.5b 采用 104D 同构 World Model + Actor 严格零误差热启 + 低学习率余弦微调（5e-5 -> 3e-5 -> 1.5e-5, 30k）
     + 直接保持 Stage 2 成熟课程 + 无随机探索噪声，仅叠加精准贴合真机硬裁剪墙内侧 0.02 rad 的轻度腰踝软边界：
     - 双踝 Pitch 目标盒 [-0.43, +0.48] / 状态盒 [-0.40, +0.45]，Roll 目标盒 ±0.25 / 状态盒 ±0.22，权 0.22 / 0.8；
     - 腰部 Roll 目标盒 ±0.22 / 状态盒 ±0.20，Pitch 目标盒 [-0.14, +0.58] / 状态盒 [-0.13, +0.52]，权 0.35 / 1.2；
     在 100% 保住 6.3b 跟速、腾空、电气安全与木地板稳健性的前提下，将 ankClip (41%–58%) 与 lrollClip (6%–14%) 压低。
"""

from __future__ import annotations

from dataclasses import replace

import torch

from supermimic.f46 import allocate_fields
from supermimic.f50 import load_actor, load_world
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
  Jog63b,
  build_leg_load_weights_63b,
)
from supermimic.f64b import soft_box_excess
from supermimic.jog60_data import balance

GROUPS = ("J65B",)

# 6.5b 热启微调超参（30k 黄金预算，低学习率保护 6.3b 步态与腾空流形）
WARMUP_STEPS_65B = 500
SMOKE_WARMUP_STEPS_65B = 40
LR_SCHEDULE_65B = (
  (0, 5e-5),
  (12000, 3e-5),
  (22000, 1.5e-5),
)

# 6.5b 贴合真机裁剪边界内侧的温和腰踝软边界（正常蹬地发力区严格 0 惩罚）
ANKLE_PITCH_TGT_BOX_65B = (-0.43, 0.48)
ANKLE_ROLL_TGT_BOX_65B = (-0.25, 0.25)
ANKLE_PITCH_Q_BOX_65B = (-0.40, 0.45)
ANKLE_ROLL_Q_BOX_65B = (-0.22, 0.22)
ANKLE_TGT_WEIGHT_65B = 0.22
ANKLE_TGT_QUAD_65B = 3.0
ANKLE_Q_WEIGHT_65B = 0.8

WAIST_ROLL_TGT_BOX_65B = (-0.22, 0.22)
WAIST_PITCH_TGT_BOX_65B = (-0.14, 0.58)
WAIST_ROLL_Q_BOX_65B = (-0.20, 0.20)
WAIST_PITCH_Q_BOX_65B = (-0.13, 0.52)
WAIST_TGT_WEIGHT_65B = 0.35
WAIST_TGT_QUAD_65B = 4.0
WAIST_Q_WEIGHT_65B = 1.2


def actor_lr_for_65b(step: int, smoke: bool = False) -> float:
  """返回 30k 微调对应的分阶段 Actor 学习率（冒烟按 150x 压缩覆盖全部三档）。"""
  eff = step * 150 if smoke else step
  lr = LR_SCHEDULE_65B[0][1]
  for threshold, val in LR_SCHEDULE_65B:
    if eff >= threshold:
      lr = val
  return lr


def compute_soft_limit_penalties_65b(
  target_all: torch.Tensor,
  q_after: torch.Tensor,
  ankle_pitch_idx: torch.Tensor,
  ankle_roll_idx: torch.Tensor,
  waist_pitch_idx: int,
  waist_roll_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """计算 6.5b 温和腰踝软边界惩罚（安全盒内严格为 0，仅在逼近真机裁剪墙时轻柔回拉）。"""
  e_ap_tgt = soft_box_excess(target_all[:, ankle_pitch_idx], *ANKLE_PITCH_TGT_BOX_65B)
  e_ar_tgt = soft_box_excess(target_all[:, ankle_roll_idx], *ANKLE_ROLL_TGT_BOX_65B)
  e_ank_tgt = torch.cat([e_ap_tgt, e_ar_tgt], dim=-1)

  e_ap_q = soft_box_excess(q_after[:, ankle_pitch_idx], *ANKLE_PITCH_Q_BOX_65B)
  e_ar_q = soft_box_excess(q_after[:, ankle_roll_idx], *ANKLE_ROLL_Q_BOX_65B)
  e_ank_q = torch.cat([e_ap_q, e_ar_q], dim=-1)

  soft_ankle = (
    ANKLE_TGT_WEIGHT_65B * (e_ank_tgt + ANKLE_TGT_QUAD_65B * e_ank_tgt.square())
    + ANKLE_Q_WEIGHT_65B * e_ank_q.square()
  ).sum(-1)

  e_wr_tgt = soft_box_excess(target_all[:, waist_roll_idx], *WAIST_ROLL_TGT_BOX_65B)
  e_wp_tgt = soft_box_excess(target_all[:, waist_pitch_idx], *WAIST_PITCH_TGT_BOX_65B)
  e_w_tgt = torch.stack([e_wr_tgt, e_wp_tgt], dim=-1)

  e_wr_q = soft_box_excess(q_after[:, waist_roll_idx], *WAIST_ROLL_Q_BOX_65B)
  e_wp_q = soft_box_excess(q_after[:, waist_pitch_idx], *WAIST_PITCH_Q_BOX_65B)
  e_w_q = torch.stack([e_wr_q, e_wp_q], dim=-1)

  soft_waist = (
    WAIST_TGT_WEIGHT_65B * (e_w_tgt + WAIST_TGT_QUAD_65B * e_w_tgt.square())
    + WAIST_Q_WEIGHT_65B * e_w_q.square()
  ).sum(-1)
  return soft_ankle, soft_waist


def configure(args) -> None:
  """配置 6.5b 基于 6.3b (80k) 的微调参数：标准 3 维速度任务（run_mode=False）、默认摩擦不变。"""
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if cfg.f65b_group not in GROUPS or not cfg.f65b_parent:
    raise ValueError(f"F1 6.5b requires group {GROUPS} and local f65b_parent dir")
  earlier = [getattr(cfg, f"f{i}_group", "") for i in (45, 46, 50, 51, 52, 61, 62, 63, 64, 65)]
  earlier += [
    getattr(cfg, "f61b_group", ""),
    getattr(cfg, "f62b_group", ""),
    getattr(cfg, "f63b_group", ""),
    getattr(cfg, "f64b_group", ""),
  ]
  earlier += [getattr(cfg, f"f{i}_parent", "") for i in (45, 46, 50, 51, 52, 60)]
  if any(earlier) or getattr(cfg, "wandb_run_path", None):
    raise ValueError("6.5b cannot combine with other experiment flags or wandb_run_path")
  if (
    cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.5b requires return sampling and 5-frame proprio")
  args.env.seed = cfg.f65b_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=False)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f65b"] = EventTermCfg(mode="startup", func=allocate_fields)


class Jog65b(Jog63b):
  """6.5b 微调钩子：100% 沿用 6.3b 大满贯步态与电气压峰 + 低 LR 热启 + 温和腰踝软边界。"""

  log_tag = "[6.5b]"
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
    self.warmup_steps = SMOKE_WARMUP_STEPS_65B if self.smoke else WARMUP_STEPS_65B
    # policy_learner 初始化直接读取 self.current_lr 作为 Actor 起步学习率 (5e-5)
    self.current_lr = LR_SCHEDULE_65B[0][1]
    print(
      f"{self.log_tag} fine-tune from 6.3b (warmup={self.warmup_steps}, "
      f"lr0={LR_SCHEDULE_65B[0][1]:.1e}, stage=2 locked, soft_box=gentle)",
      flush=True,
    )

  def explore(self, actions: torch.Tensor) -> torch.Tensor:
    """热启微调期间直接沿用 6.3b 成熟策略采集分布，不叠加冷启动随机探索噪声。"""
    return actions

  def curriculum(self, step: int) -> None:
    """直接锁定 6.3b 末期成熟 Stage 2 动力学课程（nom=0.55, combo=0.20, ankle=±0.05）。"""
    if self.stage == 2:
      return
    self.stage = 2
    self.proportions.copy_(self.targets[2])
    cfg = STAGE_CFG_62[2]
    self.nominal_prob = cfg["nominal"]
    self.combo_prob = cfg["combo"]
    self.ankle_limit = cfg["ankle"]
    self.leg_levels = self.spec.raw.new_tensor(cfg["legs"])
    self.waist_levels = self.spec.raw.new_tensor(cfg["waist"])
    print(
      f"{self.log_tag} curriculum locked stage=2 nom_p={self.nominal_prob} "
      f"combo_p={self.combo_prob} ankle=±{self.ankle_limit} "
      f"reset={self.proportions.view(-1, 4).sum(0).tolist()}",
      flush=True,
    )

  def maybe_update_lr(self, step: int, policy_learner) -> None:
    target = actor_lr_for_65b(step, smoke=self.smoke)
    if target != self.current_lr:
      self.current_lr = target
      policy_learner.set_actor_lr(target)
      print(f"{self.log_tag} actor_lr -> {target:.2e} at step {step}", flush=True)

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    gate = self.gate[frames]

    # 1. 站稳项 S（与 6.3b 完全一致）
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

    # 2. 步态项（100% 沿用 Jog63b.gait_penalty：防滑 1.5、甜点腾空 13–17 mm、锁直零静差）
    gait, details = self.gait_penalty(frames, body, reference, after, toe, heel)

    # 3. 负载项 L（100% 沿用 6.3b 电气护机参数）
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

    # 4. 6.5b 温和腰踝软边界惩罚（仅在接近真机裁剪边界时轻柔回拉）
    soft_ankle, soft_waist = compute_soft_limit_penalties_65b(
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
  "ANKLE_PITCH_Q_BOX_65B",
  "ANKLE_PITCH_TGT_BOX_65B",
  "ANKLE_Q_WEIGHT_65B",
  "ANKLE_ROLL_Q_BOX_65B",
  "ANKLE_ROLL_TGT_BOX_65B",
  "ANKLE_TGT_QUAD_65B",
  "ANKLE_TGT_WEIGHT_65B",
  "GROUPS",
  "LR_SCHEDULE_65B",
  "OutputSpec62",
  "PROFILE_NAMES",
  "PROFILE_WEIGHTS",
  "SMOKE_WARMUP_STEPS_65B",
  "STAGE_CFG_62",
  "STAGE_PHASE_RATIOS",
  "WAIST_PITCH_Q_BOX_65B",
  "WAIST_PITCH_TGT_BOX_65B",
  "WAIST_Q_WEIGHT_65B",
  "WAIST_ROLL_Q_BOX_65B",
  "WAIST_ROLL_TGT_BOX_65B",
  "WAIST_TGT_QUAD_65B",
  "WAIST_TGT_WEIGHT_65B",
  "WARMUP_STEPS_65B",
  "Jog65b",
  "actor_lr_for_65b",
  "allocate_fields",
  "balance",
  "build_leg_load_weights_63b",
  "compute_soft_limit_penalties_65b",
  "configure",
  "freeze_velocity_normalizer_61b",
  "labels_61b",
  "load_actor",
  "load_world",
  "reset_table_61b",
]
