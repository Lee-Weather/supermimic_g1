"""exp_sm_f1_5 可选训练模块：基于 SL46-40k 底座的 0 -> 2.3 m/s 走跑一体训练方案。

相对 4.6（f46.py）的核心演进：
  1. 无损继承 SL46-40k（104D SimContext 同构，0 扩维）的 Actor 与 World Model，
     预热冻结延长至 2,500 步以消化跑步腾空相与着地冲击动力学；
  2. 五档语义分层采样 [10% 纯静止, 15% 起停与走跑过渡, 25% 常规行走与全向, 35% 巡航跑, 15% 跑中转弯]，
     防止灾难性遗忘行走底座，同时保证走<->跑过渡与巡航跑的充分训练权重；
  3. 速度自适应负载惩罚 L：走速段（<1.05 m/s）维持 0.68x (88.4 N·m) 守住 SL46-40k 极低负载，
     跑速段（>=1.30 m/s）平滑放宽至 0.78x（R5_base）或 0.74x（R5_safe，叠加轻度关节角速度柔顺正则）；
  4. 跑步兼容的 gait 防拖地惩罚：跑速段允许双脚同时离地腾空，摆动净空目标线性抬升至 0.040 m，
     支撑滑移权重线性衰减以不压制自然蹬伸推进；
  5. 80k 渐进课程（前期 70% 标称先学自然腾空跑，中后期拉满 4.6 的 104D 动力学压力）+
     Fused Capturable Adam 原地分阶段余弦 LR 衰减（5e-5 -> 3e-5 -> 2e-5 -> 8e-6）。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from mjlab.managers.event_manager import requires_model_fields
import torch

from supermimic.f46 import OutputSpec46

# R5_base：跑速负载起罚 0.78x（主候选）；R5_safe：跑速负载起罚 0.74x + 轻度跑速关节角速度柔顺正则
GROUPS = ("R5_base", "R5_safe")

# 80k 预算下的分阶段余弦 Actor 学习率（2.5k 解冻后按 25k / 45k / 65k 三次原地衰减）
LR_SCHEDULE = (
  (0, 5e-5),
  (25000, 3e-5),
  (45000, 2e-5),
  (65000, 8e-6),
)

# 实验五速度范围：精准覆盖 [-0.6, 2.3] m/s 并留 0.05 余量防止 2.30 边界 clamp 堆积
F1_RUN_X_RANGE = (-0.6, 2.35)
F1_RUN_Y_RANGE = (-0.5, 0.5)
F1_RUN_WZ_RANGE = (-2.0, 2.0)
F1_RUN_NOISE = (0.08, 0.03, 0.18)


def configure(args) -> None:
  """为 5.0 走跑一体实验注入 f1_run 速度范围、噪声、随机种子与 per-env 物理场事件。"""
  from mjlab.managers.event_manager import EventTermCfg

  if args.runner.f50_group not in GROUPS or not args.runner.f50_parent:
    raise ValueError(f"F1 5.0 需要合法组名 {GROUPS} 与本地父模型目录")
  if args.runner.f45_group or args.runner.f46_group:
    raise ValueError("f50_group 不能与 f45_group / f46_group 同时启用")
  if args.runner.wandb_run_path or args.runner.sampling_mode != "return":
    raise ValueError("F1 5.0 仅支持本地权重初始化与 return 自适应采样")
  args.env.seed = args.runner.f50_seed
  vel = replace(
    args.runner.tasks.velocity,
    lin_vel_x_range=F1_RUN_X_RANGE,
    lin_vel_y_range=F1_RUN_Y_RANGE,
    ang_vel_z_range=F1_RUN_WZ_RANGE,
    command_noise=F1_RUN_NOISE,
  )
  args.runner.tasks = replace(args.runner.tasks, velocity=vel)
  args.env.events["f50"] = EventTermCfg(mode="startup", func=allocate_fields)


@requires_model_fields("actuator_forcerange", "qpos0")
def allocate_fields(env, env_ids) -> None:
  """在 CUDA Graph 捕获前声明按环境独立的力矩上限与双踝参考角字段。"""
  pass


def _resolve_ckpt(parent: str | Path, stem: str, step: int | None) -> Path:
  """优先解析指定步数检查点（如 actor_0040000.pt），未指定时回退到默认最新文件。"""
  root = Path(parent)
  if step is not None and step > 0:
    p = root / f"{stem}_{step:07d}.pt"
    if not p.exists():
      raise FileNotFoundError(f"未找到指定父模型检查点: {p}")
    return p
  p = root / f"{stem}.pt"
  if not p.exists():
    raise FileNotFoundError(f"未找到父模型检查点: {p}")
  return p


def load_world(wm, parent: str | Path, parent_step: int | None = None) -> None:
  """从 104 维 SL46 父模型零扩维无损加载世界模型，并严格校验 SimContext 维度与归一化。"""
  wm_path = _resolve_ckpt(parent, "world_model", parent_step)
  bundle = torch.load(wm_path, map_location="cpu", weights_only=True)
  old_dim = bundle["sim_context"]["mean"].shape[0]
  new_dim = wm.sim_context.mean.shape[0]
  if old_dim != new_dim:
    raise ValueError(f"F1 5.0 期望与 4.6 同构 SimContext 维度 ({new_dim})，实际父模型为 {old_dim}")
  for name, old in bundle["sim_context"].items():
    torch.testing.assert_close(wm.sim_context.state_dict()[name].cpu(), old)
  state = bundle["dynamics"]
  for name in ("action_scale", "action_offset"):
    torch.testing.assert_close(getattr(wm.dynamics, name).cpu(), state[name])
  wm.dynamics.load_state_dict(state, strict=True)
  for key, value in wm.dynamics.state_dict().items():
    torch.testing.assert_close(value.cpu(), state[key], atol=0, rtol=0)
  print(f"[5.0] 同构 104D 世界模型无损加载校验通过: {wm_path}")


def load_actor(actor, parent: str | Path, parent_step: int | None = None) -> None:
  """严格加载父模型 Actor（含 motion/velocity/history 归一化器）并逐张量核验零误差。"""
  actor_path = _resolve_ckpt(parent, "actor", parent_step)
  state = torch.load(actor_path, map_location="cpu", weights_only=True)
  actor.load_state_dict(state, strict=True)
  for key, value in actor.state_dict().items():
    torch.testing.assert_close(value.cpu(), state[key], atol=0, rtol=0)
  print(f"[5.0] 严格 Actor 与归一化器加载校验通过: {actor_path}")


def actor_lr_for(step: int, smoke: bool = False) -> float:
  """返回当前训练步对应的分阶段余弦 Actor 学习率（冒烟按 400x 压缩走完四档）。"""
  eff = step * 400 if smoke else step
  lr = LR_SCHEDULE[0][1]
  for threshold, val in LR_SCHEDULE:
    if eff >= threshold:
      lr = val
  return lr


def phase_labels_50(cmd: torch.Tensor, ends: torch.Tensor):
  """按片段边界计算五档语义标签、零速延迟门控 gate、前向步态掩码与平滑跑速权重 run_blend。

  五档分组定义（与 datasets/walk_run_v0.1 分层体检严格对齐）：
    0: 纯静止（低速稳定停稳）
    1: 起停与走<->跑过渡（静止边沿 0.5 s、0.4 s 内 |Δvx|>=0.25 或走跑桥梁 0.95<=vx<1.25）
    2: 常规行走与全向（vx<1.25 的非静止非过渡段，含后退/侧移/转向）
    3: 直线巡航跑（vx>=1.25 且 |wz|<=0.45）
    4: 跑中转弯（vx>=1.25 且 |wz|>0.45）
  """
  n = len(cmd)
  idx = torch.arange(n, device=cmd.device)
  clip = torch.searchsorted(ends, idx, right=True)
  first = torch.cat([ends.new_zeros(1), ends[:-1]])[clip]
  last = ends[clip] - 1

  still = (cmd[:, :2].square().sum(-1) < 0.05**2) & (cmd[:, 2].abs() < 0.10)
  last_move = torch.where(still, -1, idx).cummax(0).values
  age = torch.where(last_move < first, 100, idx - last_move)
  # 保留 4.5/4.6 验证有效的 0.5 s（25 帧）停步补步缓冲，随后 0.3 s（15 帧）线性拉满站稳惩罚
  gate = ((age - 25) / 15.0).clamp(0.0, 1.0)

  before = still[(idx - 25).maximum(first)]
  after = still[(idx + 25).minimum(last)]
  # 0.4 s（±10 帧）窗口内显著加减速也划入起停/走跑过渡组
  vx = cmd[:, 0]
  dvx = (vx[(idx + 10).minimum(last)] - vx[(idx - 10).maximum(first)]).abs()
  bridge = (vx >= 0.95) & (vx < 1.25)

  run_mask = vx >= 1.25
  run_turn = run_mask & (cmd[:, 2].abs() > 0.45)
  run_straight = run_mask & (~run_turn)
  transition = (~run_mask) & (
    (before != still) | (after != still) | (still & (age < 40)) | (dvx >= 0.25) | bridge
  )

  # 优先级：跑中转弯(4) / 直线跑(3) > 过渡(1) > 纯静止(0) > 常规行走与全向(2)
  group = torch.full((n,), 2, dtype=torch.long, device=cmd.device)
  group = torch.where(still, 0, group)
  group = torch.where(transition, 1, group)
  group = torch.where(run_straight, 3, group)
  group = torch.where(run_turn, 4, group)

  # 前向行走/跑步均启用自适应步态惩罚；run_blend 在 1.05 -> 1.30 m/s 间光滑过渡
  forward = (vx >= 0.35) & (cmd[:, 1].abs() < 0.30) & (cmd[:, 2].abs() < 1.20)
  run_blend = ((vx - 1.05) / 0.25).clamp(0.0, 1.0)
  return still, gate, group, forward, run_blend


class Run50:
  """实验五（0 -> 2.3 m/s 走跑一体）训练核心钩子，与 Runner/PolicyLearner 接口完全兼容。"""

  def __init__(self, runner, actor) -> None:
    cfg = runner.cfg
    env = runner.env.unwrapped
    robot = env.scene["robot"]
    wm = runner._wm
    self.ctx = wm.sim_context
    self.spec = self.ctx.specs[-1]
    assert self.spec.name == "f46"
    self.group = cfg.f50_group
    self.stand = 1.0
    self.load = 1.0
    # 主候选 R5_base 跑速起罚 0.78x (101.4 N·m)；安全对照 R5_safe 收紧至 0.74x (96.2 N·m) + 柔顺角速度正则
    self.walk_load_thresh = 0.68
    self.run_load_thresh = 0.74 if self.group == "R5_safe" else 0.78
    self.run_dq_weight = 0.002 if self.group == "R5_safe" else 0.0
    self.smoke = cfg.max_iterations == 200
    # 延长 WM 预热至 2,500 步以先吸收跑步腾空相与着地冲击动力学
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
      raise RuntimeError("5.0 需要按环境独立的 qpos0 与力矩范围字段")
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

    bodies = runner.motion_cmd.cfg.body_names
    self.feet = [bodies.index(side + "_ankle_roll_link") for side in ("left", "right")]
    self.torso = bodies.index("lumbar_pitch_link")

    motion = runner.motion
    self.motion_cmd = runner.motion_cmd
    vel = next(t for t in actor.task_specs if t.name == "velocity")
    cmd = vel.precompute_replay_goal(motion)
    motion.f45_still, self.gate, labels, self.forward, self.run_blend = phase_labels_50(
      cmd, motion.motion_ends
    )
    bins = runner.motion_cmd.bin_count
    mid = ((torch.arange(bins, device=dev) + 0.5) * (len(labels) - 2) / bins).long()
    self.bin_labels = labels[mid]
    # 五档目标配比：[10% 纯静止, 15% 起停与走跑过渡, 25% 常规行走与全向, 35% 直线巡航跑, 15% 跑中转弯]
    self.proportions = cmd.new_tensor([0.10, 0.15, 0.25, 0.35, 0.15])
    self.onehot = torch.nn.functional.one_hot(self.bin_labels, 5).float()
    assert (self.onehot.sum(0) > 0).all(), f"存在空语义分组 bin: {self.onehot.sum(0).tolist()}"
    self.labels = labels
    self.samples = cmd.new_zeros(5)
    self.stage = -1
    self.nominal_prob = 0.70
    self.current_lr = LR_SCHEDULE[0][1]
    print(
      "[5.0]",
      self.group,
      "warmup",
      self.warmup_steps,
      "load_thresh",
      (self.walk_load_thresh, self.run_load_thresh),
      "dq_w",
      self.run_dq_weight,
      "seed",
      cfg.f50_seed,
      "proportions",
      self.proportions.tolist(),
      "bins",
      self.onehot.sum(0).long().tolist(),
      "lr0",
      self.current_lr,
      flush=True,
    )

  def weights(self, probs: torch.Tensor) -> torch.Tensor:
    """在五类语义分组间强制维持 [0.10, 0.15, 0.25, 0.35, 0.15] 配比，组内沿用自适应权重。"""
    mass = (self.onehot * probs[:, None]).sum(0)
    return probs * (self.proportions / mass.clamp_min(1e-12))[self.bin_labels]

  def curriculum(self, step: int) -> None:
    """80k 渐进动力学课程：2.5k / 20k / 35k / 50k 分步加压（前期 70% 标称先学稳跑步态）。"""
    progress = step * 400 if self.smoke else step
    stage = sum(progress >= t for t in (2500, 20000, 35000, 50000))
    if stage == self.stage:
      return
    self.stage = stage
    self.leg_levels = self.spec.raw.new_tensor([1.0, 0.85, 0.75, 0.65, 0.58][: stage + 1])
    self.waist_levels = self.spec.raw.new_tensor([1.0, 0.90, 0.82, 0.75, 0.75][: stage + 1])
    # 前期 70% 标称降低探索阻力，中后期回到 50% 标称对齐 4.6 真机压测余量
    self.nominal_prob = (0.70, 0.70, 0.60, 0.50, 0.50)[stage]
    print(
      "[5.0] curriculum",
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
    """按 80k 余弦衰减表原地更新 Actor 学习率（CUDA Graph 零重建）。"""
    target_lr = actor_lr_for(step, smoke=self.smoke)
    if target_lr != self.current_lr:
      self.current_lr = target_lr
      policy_learner.set_actor_lr(target_lr)
      print(f"[5.0] actor_lr -> {target_lr:.2e} at step {step}", flush=True)

  def reset(self, done: torch.Tensor) -> None:
    """回合边界采样动力学条件：按课程阶段从 70% 标称过渡到 50% 标称 + 全压力组合。"""
    raw = self.spec.raw
    u, v, w, z = torch.rand(4, len(raw), device=raw.device)
    leg_scale = self.leg_levels[(u * len(self.leg_levels)).long()]
    waist_scale = self.waist_levels[(z * len(self.waist_levels)).long()]
    leg_scale = torch.where(w < self.nominal_prob, 1.0, leg_scale)
    waist_scale = torch.where(w < self.nominal_prob, 1.0, waist_scale)

    offset = (v * 2.0 - 1.0) * 0.01
    if self.stage == 2:
      offset = torch.where(v > 0.80, 0.020, offset)
    elif self.stage == 3:
      offset = torch.where(v > 0.78, 0.025, offset)
    elif self.stage >= 4:
      offset = torch.where(v > 0.85, 0.035, torch.where(v > 0.70, 0.025, offset))
    # 保证纯标称与仅出力/仅踝偏单因素样本共存
    offset = torch.where((w < 0.35) | (w > 0.82) | (self.stage == 0), 0.0, offset)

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
    """计算 5.0 可微奖励惩罚（跑步兼容 G + 强化 S + 速度自适应混合 L + 可选跑速柔顺正则）。"""
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    rb = self.run_blend[frames]

    # 1. 强化站稳惩罚 S（完整沿用 4.6 验证配方，零速与回零保持笔直）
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
    stable = self.gate[frames] * (
      0.5 * xy
      + 1.5 * pitch_lean
      + 0.8 * roll_lean
      + 1.8 * waist_p
      + 0.8 * waist_r
      + 40.0 * lifted.square()
    )

    # 2. 跑步兼容的防拖地与支撑滑移惩罚 G
    #    - 跑速段允许双脚同时离地腾空（ref_z > 0.055 也计为摆动腿），摆动净空目标 0.022 -> 0.040 m；
    #    - 跑速段支撑脚滑移权重由 0.06 衰减至 0.015，避免压制高速蹬地推进。
    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    rel_lifted = (ref_z - ref_z.amin(-1, keepdim=True)) > 0.015
    flight_lifted = (rb[:, None] > 0.5) & (ref_z > 0.055)
    swing = (ref_v > 0.25) & (rel_lifted | flight_lifted)
    support = (ref_v < 0.01) & (ref_z < 0.055)
    speed = vel[:, feet, :2].square().sum(-1)
    clearance = toe.minimum(heel)
    target_clear = (0.022 + 0.018 * rb)[:, None]
    support_w = (0.06 * (1.0 - 0.75 * rb))[:, None]
    drag = (0.01 - toe).relu() * speed
    gait = self.forward[frames] * (
      swing * (80.0 * (target_clear - clearance).relu().square() + 1.5 * drag)
      + support * support_w * speed
    ).sum(-1)

    # 3. 速度自适应混合一二阶八髋膝负载惩罚 L
    #    走速段保持 0.68x (88.4 N·m)，跑速段平滑升至 0.78x (R5_base) 或 0.74x (R5_safe)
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

    # 4. 可选跑速关节角速度柔顺正则（仅 R5_safe 开启且仅作用于跑速段，保护着地减速器冲击）
    if self.run_dq_weight > 0.0:
      dq_reg = self.run_dq_weight * rb * (dq[:, self.legs] / 10.0).square().mean(-1)
      overload = overload + dq_reg

    stats = torch.stack(
      [gait.mean(), stable.mean(), overload.mean(), tau.abs().amax(), self.gate[frames].mean()]
    ).detach()
    return gait + self.stand * stable + self.load * overload, stats


__all__ = [
  "F1_RUN_NOISE",
  "F1_RUN_WZ_RANGE",
  "F1_RUN_X_RANGE",
  "F1_RUN_Y_RANGE",
  "GROUPS",
  "LR_SCHEDULE",
  "OutputSpec46",
  "Run50",
  "actor_lr_for",
  "allocate_fields",
  "configure",
  "load_actor",
  "load_world",
  "phase_labels_50",
]
