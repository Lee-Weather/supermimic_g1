"""exp_sm_f1_5.1 高腾空跑步单版本模块（R51，基于 SL46-40k 无损底座）。

针对 5.0 评估暴露的“低腾空贴地快走、0.8~1.5 m/s 过渡空白、部署 1 kHz 掉速、
过弯腰与强负载/弱腿压力压制蹬地”问题，本版本仅聚焦单一候选 R51（不设 safe 对照），
保留 SM_MIX_MOTION=0.5 / SM_MIX_VELOCITY=0.5 多任务配比，做五项定向改进：
  1. 可微双脚腾空对齐项 airborne：当参考双脚同时离地 (>18 mm) 且处于跑速段时，
     直接用“参考双脚最低高度 - 实际双脚最低净空”的一二阶残差与骨盆高度残差驱动
     BPTT 梯度推高离地；同时将跑速段摆动净空目标由 0.040 m 抬升至 0.055 m；
  2. 松绑跑速负载惩罚 L 与 80k 轻压物理课程：走速 (<1.05 m/s) 放宽至 0.72x (93.6 N·m)，
     跑速 (>=1.30 m/s) 大幅放宽至 0.90x (117.0 N·m) 且 L 总权重降至 0.5；课程全程保持
     75% 标称物理、弱腿下限抬高至 0.78、踝偏收窄至 [-0.01, +0.025 rad]，不再压制蹬起；
  3. 五档采样重配 [8% 纯静止, 22% 起停与中速衔接(0.65~1.25), 10% 低速行走与全向,
     45% 直线巡航跑, 15% 跑中转弯]，并在直线巡航跑内对 manifest.json 标注的
     高腾空片段（flight_ratio >= 20%）施加 2.0x 先验采样乘子；
  4. 移动段过度弯腰软护栏：非零速段对 |lumbar_pitch| > 0.28 rad (~16°) 与
     |lumbar_roll| > 0.20 rad (~11.5°) 施加轻量二次软护栏，抑制高速跑与转弯塌腰；
  5. 完整保留 5.0 的 SL46-40k 同构 104D 无损加载、2,500 步 WM 预热冻结与
     80k 分阶段余弦 Actor LR 原地衰减（5e-5 -> 3e-5 -> 2e-5 -> 8e-6）。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.f46 import OutputSpec46
from supermimic.f50 import (
  F1_RUN_NOISE,
  F1_RUN_WZ_RANGE,
  F1_RUN_X_RANGE,
  F1_RUN_Y_RANGE,
  LR_SCHEDULE,
  actor_lr_for,
  allocate_fields,
  load_actor,
  load_world,
)

# 5.1 单一高腾空主候选（不设 safe 对照）
GROUPS = ("R51",)

# 五档重配目标占比：[8% 纯静止, 22% 起停与中速衔接, 10% 低速行走与全向, 45% 直线巡航跑, 15% 跑中转弯]
PROPORTIONS_51 = (0.08, 0.22, 0.10, 0.45, 0.15)
HIGH_FLIGHT_THRESHOLD = 0.20
HIGH_FLIGHT_BOOST = 2.0


def configure(args) -> None:
  """为 5.1 高腾空跑步实验注入 f1_run 速度范围、噪声、随机种子与 per-env 物理场事件。"""
  from mjlab.managers.event_manager import EventTermCfg

  if args.runner.f51_group not in GROUPS or not args.runner.f51_parent:
    raise ValueError(f"F1 5.1 需要合法组名 {GROUPS} 与本地父模型目录")
  if args.runner.f45_group or args.runner.f46_group or args.runner.f50_group:
    raise ValueError("f51_group 不能与 f45_group / f46_group / f50_group 同时启用")
  if args.runner.wandb_run_path or args.runner.sampling_mode != "return":
    raise ValueError("F1 5.1 仅支持本地权重初始化与 return 自适应采样")
  args.env.seed = args.runner.f51_seed
  vel = replace(
    args.runner.tasks.velocity,
    lin_vel_x_range=F1_RUN_X_RANGE,
    lin_vel_y_range=F1_RUN_Y_RANGE,
    ang_vel_z_range=F1_RUN_WZ_RANGE,
    command_noise=F1_RUN_NOISE,
  )
  args.runner.tasks = replace(args.runner.tasks, velocity=vel)
  args.env.events["f51"] = EventTermCfg(mode="startup", func=allocate_fields)


def phase_labels_51(cmd: torch.Tensor, ends: torch.Tensor):
  """按片段边界计算 5.1 五档语义标签、零速延迟门控 gate、前向步态掩码与平滑跑速权重 run_blend。

  相对 5.0 的关键调整：
    - 将中速过渡桥区间由 [0.95, 1.25) 扩展为 [0.65, 1.25)，专门覆盖 5.0 暴露的
      0.80~1.50 m/s 失稳空白带，配合 Group 1 的 22% 采样占比打通走<->跑连续切换；
    - Group 2 收缩至 <0.65 m/s 的低速行走与全向段（占比降至 10%），释放采样预算给跑速段。
  """
  n = len(cmd)
  idx = torch.arange(n, device=cmd.device)
  clip = torch.searchsorted(ends, idx, right=True)
  first = torch.cat([ends.new_zeros(1), ends[:-1]])[clip]
  last = ends[clip] - 1

  still = (cmd[:, :2].square().sum(-1) < 0.05**2) & (cmd[:, 2].abs() < 0.10)
  last_move = torch.where(still, -1, idx).cummax(0).values
  age = torch.where(last_move < first, 100, idx - last_move)
  # 保留 0.5 s（25 帧）停步补步缓冲，随后 0.3 s（15 帧）线性拉满站稳惩罚
  gate = ((age - 25) / 15.0).clamp(0.0, 1.0)

  before = still[(idx - 25).maximum(first)]
  after = still[(idx + 25).minimum(last)]
  vx = cmd[:, 0]
  dvx = (vx[(idx + 10).minimum(last)] - vx[(idx - 10).maximum(first)]).abs()
  # 0.65 <= vx < 1.25 全部纳入走跑过渡衔接组
  bridge = (vx >= 0.65) & (vx < 1.25)

  run_mask = vx >= 1.25
  run_turn = run_mask & (cmd[:, 2].abs() > 0.45)
  run_straight = run_mask & (~run_turn)
  transition = (~run_mask) & (
    (before != still) | (after != still) | (still & (age < 40)) | (dvx >= 0.25) | bridge
  )

  # 优先级：跑中转弯(4) / 直线跑(3) > 起停与中速衔接(1) > 纯静止(0) > 低速行走与全向(2)
  group = torch.full((n,), 2, dtype=torch.long, device=cmd.device)
  group = torch.where(still, 0, group)
  group = torch.where(transition, 1, group)
  group = torch.where(run_straight, 3, group)
  group = torch.where(run_turn, 4, group)

  forward = (vx >= 0.35) & (cmd[:, 1].abs() < 0.30) & (cmd[:, 2].abs() < 1.20)
  run_blend = ((vx - 1.05) / 0.25).clamp(0.0, 1.0)
  return still, gate, group, forward, run_blend


def build_high_flight_bin_prior(
  motion_file: str | list[str] | Path | None,
  motion_names: list[str],
  motion_ends: torch.Tensor,
  bin_mid_frames: torch.Tensor,
  bin_labels: torch.Tensor,
  threshold: float = HIGH_FLIGHT_THRESHOLD,
  boost: float = HIGH_FLIGHT_BOOST,
) -> tuple[torch.Tensor, int]:
  """读取同数据集 manifest.json，为直线巡航跑内高腾空片段（flight_ratio >= 20%）生成组内先验乘子。

  未找到 manifest.json 或列表为空时安全回退为全 1.0，不阻塞单元测试或单文件回放。
  """
  prior = torch.ones(len(bin_labels), dtype=torch.float32, device=bin_labels.device)
  if not motion_file or isinstance(motion_file, list):
    return prior, 0
  p = Path(motion_file)
  manifest_path = (p.parent / "manifest.json") if p.is_dir() else (p.parent / "manifest.json")
  if not manifest_path.exists():
    return prior, 0

  data = json.loads(manifest_path.read_text(encoding="utf-8"))
  flight_by_name = {
    item["name"]: float(item.get("flight_ratio", 0.0))
    for item in data.get("run_clips_kept", [])
    if "name" in item
  }
  if not flight_by_name:
    return prior, 0

  clip_ids = torch.searchsorted(motion_ends, bin_mid_frames, right=True).clamp(
    max=len(motion_names) - 1
  )
  boosted_bins = 0
  clip_ids_cpu = clip_ids.tolist()
  labels_cpu = bin_labels.tolist()
  boost_mask = [False] * len(labels_cpu)
  for i, (cid, lbl) in enumerate(zip(clip_ids_cpu, labels_cpu, strict=True)):
    if lbl == 3 and flight_by_name.get(motion_names[cid], 0.0) >= threshold:
      boost_mask[i] = True
      boosted_bins += 1
  if boosted_bins > 0:
    mask_t = torch.tensor(boost_mask, dtype=torch.bool, device=bin_labels.device)
    prior = torch.where(mask_t, prior * float(boost), prior)
  return prior, boosted_bins


class Run51:
  """实验 5.1（R51 高腾空单版本）训练核心钩子，与 Runner / PolicyLearner 完全兼容。"""

  def __init__(self, runner, actor) -> None:
    cfg = runner.cfg
    env = runner.env.unwrapped
    robot = env.scene["robot"]
    wm = runner._wm
    self.ctx = wm.sim_context
    self.spec = self.ctx.specs[-1]
    assert self.spec.name == "f46"
    self.group = cfg.f51_group
    self.stand = 1.0
    # 5.1 松绑负载惩罚：总权重由 1.0 降至 0.5，走/跑阈值放宽至 0.72x / 0.90x
    self.load = 0.5
    self.walk_load_thresh = 0.72
    self.run_load_thresh = 0.90
    self.smoke = cfg.max_iterations == 200
    self.warmup_steps = 40 if self.smoke else 2500

    names = list(robot.joint_names)
    dev = env.device
    legs = [i for i, n in enumerate(names) if "_hip_" in n or "_knee_" in n]
    ankles = [i for i, n in enumerate(names) if n.endswith("_ankle_pitch_joint")]
    assert len(legs) == 8 and len(ankles) == 2 and len(names) == 29
    self.waist = names.index("lumbar_pitch_joint")
    self.waist_roll = names.index("lumbar_roll_joint")
    self.legs = torch.tensor(legs, device=dev)
    self.qadr = robot.data.indexing.joint_q_adr[ankles]
    self.model = env.sim.model
    self.qbase = self.model.qpos0[:, self.qadr].clone()

    ids = {
      j: c
      for act in robot.actuators
      for j, c in zip(act.target_ids.tolist(), act.global_ctrl_ids.tolist(), strict=True)
    }
    ctrls = [ids[j] for j in legs]
    self.ctrl = torch.tensor(ctrls, device=dev)
    self.waist_ctrl = ids[self.waist]
    self.gain = self.model.actuator_gainprm[:, self.ctrl, 0].clone()
    self.bias = self.model.actuator_biasprm[:, self.ctrl, 1:3].clone()
    self.force = self.model.actuator_forcerange[:, self.ctrl].clone()
    self.waist_gain = self.model.actuator_gainprm[:, self.waist_ctrl, 0].clone()
    self.waist_bias = self.model.actuator_biasprm[:, self.waist_ctrl, 1:3].clone()
    self.waist_force = self.model.actuator_forcerange[:, self.waist_ctrl].clone()

    if self.qbase.shape[0] != env.num_envs or self.force.shape[0] != env.num_envs:
      raise RuntimeError("5.1 需要按环境独立的 qpos0 与力矩范围字段")
    torch.testing.assert_close(self.bias[..., 0], -self.gain)
    torch.testing.assert_close(self.force[..., 0], -self.force[..., 1])
    self.limit = self.force[0, :, 1]
    assert (self.limit > 0).all()

    pd = next(s for s in self.ctx.specs if s.name == "pd_gains_leg_lumbar")
    pd.original = pd.read(env).clone()
    col = self.ctx.find(pd.name).start
    pos = [pd._ctrl_ids.tolist().index(i) for i in ctrls]
    self.kcol = torch.tensor([col + i for i in pos], device=dev)
    self.dcol = self.kcol + pd.dim // 2
    self.kp = pd._default_kp[pos]
    self.kd = -pd._default_neg_kd[pos]
    self.bounds = robot.data.joint_pos_limits[0, self.legs]
    self.dyn = wm.dynamics

    bodies = list(runner.motion_cmd.cfg.body_names)
    self.pelvis = bodies.index("pelvis") if "pelvis" in bodies else 0
    self.feet = [bodies.index(side + "_ankle_roll_link") for side in ("left", "right")]
    self.torso = bodies.index("lumbar_pitch_link")

    motion = runner.motion
    self.motion_cmd = runner.motion_cmd
    vel = next(t for t in actor.task_specs if t.name == "velocity")
    cmd = vel.precompute_replay_goal(motion)
    motion.f45_still, self.gate, labels, self.forward, self.run_blend = phase_labels_51(
      cmd, motion.motion_ends
    )
    bins = runner.motion_cmd.bin_count
    mid = ((torch.arange(bins, device=dev) + 0.5) * (len(labels) - 2) / bins).long()
    self.bin_labels = labels[mid]
    self.proportions = cmd.new_tensor(PROPORTIONS_51)
    self.onehot = torch.nn.functional.one_hot(self.bin_labels, 5).float()
    assert (self.onehot.sum(0) > 0).all(), f"存在空语义分组 bin: {self.onehot.sum(0).tolist()}"
    self.bin_prior, boosted_bins = build_high_flight_bin_prior(
      getattr(runner.motion_cmd.cfg, "motion_file", None),
      getattr(motion, "motion_names", []),
      motion.motion_ends,
      mid,
      self.bin_labels,
    )
    self.labels = labels
    self.samples = cmd.new_zeros(5)
    self.stage = -1
    self.nominal_prob = 0.75
    self.current_lr = LR_SCHEDULE[0][1]
    print(
      "[5.1]",
      self.group,
      "warmup",
      self.warmup_steps,
      "load_w",
      self.load,
      "load_thresh",
      (self.walk_load_thresh, self.run_load_thresh),
      "seed",
      cfg.f51_seed,
      "proportions",
      self.proportions.tolist(),
      "bins",
      self.onehot.sum(0).long().tolist(),
      "high_flight_bins",
      boosted_bins,
      "lr0",
      self.current_lr,
      flush=True,
    )

  def weights(self, probs: torch.Tensor) -> torch.Tensor:
    """组内叠加高腾空先验乘子，组间强制维持 [0.08, 0.22, 0.10, 0.45, 0.15] 配比。"""
    weighted = probs * self.bin_prior
    mass = (self.onehot * weighted[:, None]).sum(0)
    return weighted * (self.proportions / mass.clamp_min(1e-12))[self.bin_labels]

  def curriculum(self, step: int) -> None:
    """80k 轻压动力学课程：全程保持 75% 标称，弱腿下限抬高至 0.78，不压制高速蹬起腾空。"""
    progress = step * 400 if self.smoke else step
    stage = sum(progress >= t for t in (2500, 20000, 40000, 55000))
    if stage == self.stage:
      return
    self.stage = stage
    leg_table = [1.0, 0.90, 0.84, 0.78, 0.78]
    waist_table = [1.0, 0.92, 0.85, 0.85, 0.85]
    self.leg_levels = self.spec.raw.new_tensor(leg_table[: stage + 1])
    self.waist_levels = self.spec.raw.new_tensor(waist_table[: stage + 1])
    self.nominal_prob = 0.75
    print(
      "[5.1] curriculum",
      step,
      "stage=",
      stage,
      "nom_p=",
      self.nominal_prob,
      "leg=",
      self.leg_levels.tolist(),
      "waist=",
      self.waist_levels.tolist(),
      flush=True,
    )

  def maybe_update_lr(self, step: int, policy_learner) -> None:
    """按 80k 分阶段余弦表原地更新 Actor 学习率（CUDA Graph 零重建）。"""
    target_lr = actor_lr_for(step, smoke=self.smoke)
    if target_lr != self.current_lr:
      self.current_lr = target_lr
      policy_learner.set_actor_lr(target_lr)
      print(f"[5.1] actor_lr -> {target_lr:.2e} at step {step}", flush=True)

  def reset(self, done: torch.Tensor) -> None:
    """回合边界采样轻压物理条件（75% 标称 + 25% 温和弱腿/轻踝偏）。"""
    raw = self.spec.raw
    u, v, w, z = torch.rand(4, len(raw), device=raw.device)
    leg_scale = self.leg_levels[(u * len(self.leg_levels)).long()]
    waist_scale = self.waist_levels[(z * len(self.waist_levels)).long()]
    leg_scale = torch.where(w < self.nominal_prob, 1.0, leg_scale)
    waist_scale = torch.where(w < self.nominal_prob, 1.0, waist_scale)

    # 双踝偏移温和控制在 [-0.01, +0.025 rad]，避免 5.0 阶段 +0.035 rad 诱发高频软墙碰撞
    offset = (v * 2.0 - 1.0) * 0.01
    if self.stage == 2:
      offset = torch.where(v > 0.82, 0.018, offset)
    elif self.stage >= 3:
      offset = torch.where(v > 0.80, 0.025, offset)
    offset = torch.where((w < 0.60) | (w > 0.90) | (self.stage == 0), 0.0, offset)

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

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    """计算 5.1 可微奖励惩罚（高净空 G + 双脚腾空对齐 airborne + 站稳 S + 移动弯腰护栏 + 松绑 L）。"""
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    rb = self.run_blend[frames]
    gate = self.gate[frames]

    # 1. 站稳惩罚 S（完整保住零速直立与回零稳停）+ 移动段过度弯腰软护栏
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
    # 非零速段抑制高速/过渡/转弯过弯腰（>16° 俯仰或 >11.5° 侧倾起罚）
    waist_guard = (1.0 - gate) * (
      2.0 * (after[:, self.waist].abs() - 0.28).relu().square()
      + 2.0 * (after[:, self.waist_roll].abs() - 0.20).relu().square()
    )
    stable_total = stable + waist_guard

    # 2. 跑步高净空防拖地惩罚 G + 可微双脚腾空高度对齐项 airborne
    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    rel_lifted = (ref_z - ref_z.amin(-1, keepdim=True)) > 0.015
    flight_lifted = (rb[:, None] > 0.3) & (ref_z > 0.052)
    swing = (ref_v > 0.25) & (rel_lifted | flight_lifted)
    support = (ref_v < 0.01) & (ref_z < 0.055)
    speed = vel[:, feet, :2].square().sum(-1)
    clearance = toe.minimum(heel)
    # 跑速段摆动净空目标由 0.040 m 抬升至 0.055 m；支撑滑移进一步放松以释放高速蹬伸
    target_clear = (0.022 + 0.033 * rb)[:, None]
    support_w = (0.06 * (1.0 - 0.80 * rb))[:, None]
    drag = (0.01 - toe).relu() * speed
    gait = self.forward[frames] * (
      swing * (80.0 * (target_clear - clearance).relu().square() + 1.5 * drag)
      + support * support_w * speed
    ).sum(-1)

    # 双脚腾空对齐项：仅在参考双脚同时高于地面 >18 mm 且处于跑速段时生效
    ref_both_z = (ref_z - 0.034).amin(-1)
    air_mask = (ref_both_z > 0.018) & (rb > 0.2)
    act_both_z = clearance.amin(-1)
    air_err = (ref_both_z.clamp(max=0.075) - act_both_z).relu()
    root_err = (reference[0][:, self.pelvis, 2] - pos[:, self.pelvis, 2]).relu()
    airborne = air_mask.float() * (
      0.8 * air_err + 12.0 * air_err.square() + 2.0 * root_err.square()
    )
    gait_total = gait + airborne

    # 3. 松绑速度自适应八髋膝负载惩罚 L（走 0.72x -> 跑 0.90x，总权重 0.5）
    gains = self.ctx.mean + ctx * self.ctx.scale
    target = self.dyn.proc(executed)[:, self.legs].clamp(
      self.bounds[:, 0], self.bounds[:, 1]
    )
    tau = self.kp * gains[:, self.kcol] * (target - q[:, self.legs])
    tau = tau - self.kd * gains[:, self.dcol] * dq[:, self.legs]
    thresh = (self.walk_load_thresh + (self.run_load_thresh - self.walk_load_thresh) * rb)[:, None]
    excess = (tau.abs() / self.limit - thresh).relu()
    mix = excess + 4.0 * excess.square()
    overload = 8.0 * mix.amax(-1) + 4.0 * mix.mean(-1)

    stats = torch.stack(
      [gait_total.mean(), stable_total.mean(), overload.mean(), tau.abs().amax(), gate.mean()]
    ).detach()
    return gait_total + self.stand * stable_total + self.load * overload, stats


__all__ = [
  "F1_RUN_NOISE",
  "F1_RUN_WZ_RANGE",
  "F1_RUN_X_RANGE",
  "F1_RUN_Y_RANGE",
  "GROUPS",
  "HIGH_FLIGHT_BOOST",
  "HIGH_FLIGHT_THRESHOLD",
  "LR_SCHEDULE",
  "OutputSpec46",
  "PROPORTIONS_51",
  "Run51",
  "actor_lr_for",
  "allocate_fields",
  "build_high_flight_bin_prior",
  "configure",
  "load_actor",
  "load_world",
  "phase_labels_51",
]
