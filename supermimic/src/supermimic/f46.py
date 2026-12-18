"""exp_sm_f1_4.6 可选训练模块：基于 4.5 消融结论的五项精准改进。

相比 4.5（f45.py）的核心升级：
  1. 分层采样重平衡为 [14% 站立, 18% 起停过渡, 50% 常速快走, 18% 其他方向]，
     非静止帧速度噪声回调至 (0.08, 0.03, 0.18)，静止帧继续严格置零去噪；
  2. 强化站稳惩罚 S：提升 lumbar_pitch 权重（1.0 -> 1.8），补齐躯干侧倾与腰横滚惩罚；
  3. 修正负载惩罚 L 量级：由失效的纯二次项改为 0.68x 起罚的一阶+二阶混合项，
     使 100 N·m 附近惩罚与 gait/stand 同量级；
  4. 补全动力学课程：新增腰部 lumbar_pitch 出力缩放 [0.75, 1.0]，双踝偏移拓宽至 +0.035 rad
     （SimContext 由 101 维扩至 104 维，新 3 列零初始化），标称回合比例由 40% 提至 50%；
  5. 50k 黄金微调预算 + 分阶段余弦学习率衰减（6e-5 -> 4e-5 -> 2.5e-5 -> 1e-5），
     在 20k/30k/40k 同步更新 Adam 与 Muon 学习率并重建 CUDA Graph，根治后期过拟合粘地。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from mjlab.managers.event_manager import requires_model_fields
import torch

from supermimic.f45 import check_frozen, load_actor, phase_labels

# S46：仅开强化 S（主候选）；SL46：开强化 S + 修正量级的新 L（强载对照）
GROUPS = ("S46", "SL46")

# 50k 预算下的分阶段余弦学习率（1k 解冻后按 20k / 30k / 40k 三次下调，同步 Adam 与 Muon）
LR_SCHEDULE = (
  (0, 6e-5),
  (20000, 4e-5),
  (30000, 2.5e-5),
  (40000, 1e-5),
)


def configure(args) -> None:
  """为 4.6 实验注入速度噪声、随机种子与 per-env 物理场分配事件。"""
  from mjlab.managers.event_manager import EventTermCfg

  if args.runner.f46_group not in GROUPS or not args.runner.f46_parent:
    raise ValueError(f"F1 4.6 需要合法组名 {GROUPS} 与本地父模型目录")
  if args.runner.f45_group:
    raise ValueError("f45_group 与 f46_group 不能同时启用")
  if args.runner.wandb_run_path or args.runner.sampling_mode != "return":
    raise ValueError("F1 4.6 仅支持本地权重初始化与 return 自适应采样")
  args.env.seed = args.runner.f46_seed
  # 回调非静止帧命令噪声至 (0.08, 0.03, 0.18)，改善起步加速与 0.60 m/s 线性跟速
  vel = replace(args.runner.tasks.velocity, command_noise=(0.08, 0.03, 0.18))
  args.runner.tasks = replace(args.runner.tasks, velocity=vel)
  args.env.events["f46"] = EventTermCfg(mode="startup", func=allocate_fields)


@requires_model_fields("actuator_forcerange", "qpos0")
def allocate_fields(env, env_ids) -> None:
  """在 CUDA Graph 捕获前声明按环境独立的力矩上限与双踝参考角字段。"""
  pass


class OutputSpec46:
  """4.6 专属 3 维 SimContext：[8髋膝出力比例, 双踝Pitch偏移, 腰部Pitch出力比例]。"""

  name = "f46"
  dim = 3

  def bind(self, env):
    self.raw = torch.zeros(env.num_envs, 3, device=env.device)
    self.raw[:, 0] = 1.0  # 8 髋膝出力比例默认值
    self.raw[:, 1] = 0.0  # 双踝 Pitch 参考角偏移默认值 [rad]
    self.raw[:, 2] = 1.0  # 腰部 lumbar_pitch 出力比例默认值
    return [(0.58, 1.0), (-0.01, 0.035), (0.75, 1.0)]

  def read(self, env):
    return self.raw


def load_world(wm, parent: str | Path) -> None:
  """从 101 维父模型无损加载世界模型，并将新增的 3 列输入权重零初始化。"""
  bundle = torch.load(Path(parent) / "world_model.pt", map_location="cpu", weights_only=True)
  old_dim = bundle["sim_context"]["mean"].shape[0]
  new_dim = wm.sim_context.mean.shape[0]
  pad_cols = new_dim - old_dim
  if pad_cols != 3:
    raise ValueError(f"期望 SimContext 扩维 +3 (101->104)，实际 {old_dim}->{new_dim}")
  for name, old in bundle["sim_context"].items():
    torch.testing.assert_close(wm.sim_context.state_dict()[name][:-pad_cols].cpu(), old)
  state = bundle["dynamics"]
  for name in ("action_scale", "action_offset"):
    torch.testing.assert_close(getattr(wm.dynamics, name).cpu(), state[name])
  new_state = wm.dynamics.state_dict()
  changed = [k for k, v in state.items() if new_state[k].shape != v.shape]
  if len(changed) != 1 or not changed[0].startswith("mlp."):
    raise ValueError(f"世界模型首层权重形状异常: {changed}")
  key = changed[0]
  old_w = state[key]
  state[key] = torch.nn.functional.pad(old_w, (0, pad_cols))
  wm.dynamics.load_state_dict(state, strict=True)
  # 验证新列置零后首层线性前激活与父模型严格一致
  probe = torch.linspace(-1.0, 1.0, old_w.shape[1] * 8).reshape(8, -1)
  torch.testing.assert_close(
    torch.nn.functional.pad(probe, (0, pad_cols), value=1.0) @ state[key].T,
    probe @ old_w.T,
    atol=1e-5,
    rtol=1e-5,
  )
  print(f"[4.6] {key} {list(old_w.shape)} -> {list(state[key].shape)}, 新 3 列零初始化校验通过")


def actor_lr_for(step: int, smoke: bool = False) -> float:
  """返回当前训练步对应的分阶段余弦 Actor 学习率。"""
  eff = step * 250 if smoke else step
  lr = LR_SCHEDULE[0][1]
  for threshold, val in LR_SCHEDULE:
    if eff >= threshold:
      lr = val
  return lr


class Walk46:
  """4.6 训练核心钩子：与 Walk45 保持接口兼容，直接复用 Runner/WM 主流程。"""

  def __init__(self, runner, actor) -> None:
    cfg = runner.cfg
    env = runner.env.unwrapped
    robot = env.scene["robot"]
    wm = runner._wm
    self.ctx = wm.sim_context
    self.spec = self.ctx.specs[-1]
    assert self.spec.name in ("f46", "f61", "f62")
    if getattr(cfg, "f65b_group", ""):
      self.group = "I65B"
    elif getattr(cfg, "f65_group", ""):
      self.group = "I65"
    elif getattr(cfg, "f64b_group", ""):
      self.group = "I64B"
    elif getattr(cfg, "f64_group", ""):
      self.group = "I64"
    elif getattr(cfg, "f63b_group", ""):
      self.group = "I63B"
    elif getattr(cfg, "f63_group", ""):
      self.group = "I63"
    elif getattr(cfg, "f62b_group", ""):
      self.group = "I62B"
    elif getattr(cfg, "f62_group", ""):
      self.group = "I62"
    elif getattr(cfg, "f61b_group", ""):
      self.group = "I61B"
    elif getattr(cfg, "f61_group", ""):
      self.group = "I61"
    elif getattr(cfg, "f60_parent", ""):
      self.group = "I60"
    else:
      self.group = cfg.f46_group
    # 4.6 两组均开启强化版站稳项 S；SL46 及 6.x 系列开启修正量级的新版混合负载项 L
    self.stand = 1.0
    self.load = float(self.group in ("SL46", "I60", "I61", "I61B", "I62", "I62B", "I63", "I63B", "I64", "I64B", "I65", "I65B"))
    self.smoke = cfg.max_iterations == 200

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
    # 备份原始 8 髋膝与腰 Pitch 增益/限幅用于按回合动态缩放
    self.gain = self.model.actuator_gainprm[:, self.ctrl, 0].clone()
    self.bias = self.model.actuator_biasprm[:, self.ctrl, 1:3].clone()
    self.force = self.model.actuator_forcerange[:, self.ctrl].clone()
    self.waist_gain = self.model.actuator_gainprm[:, self.waist_ctrl, 0].clone()
    self.waist_bias = self.model.actuator_biasprm[:, self.waist_ctrl, 1:3].clone()
    self.waist_force = self.model.actuator_forcerange[:, self.waist_ctrl].clone()

    if self.qbase.shape[0] != env.num_envs or self.force.shape[0] != env.num_envs:
      raise RuntimeError("4.6 需要按环境独立的 qpos0 与力矩范围字段")
    torch.testing.assert_close(self.bias[..., 0], -self.gain)
    torch.testing.assert_close(self.force[..., 0], -self.force[..., 1])
    self.limit = self.force[0, :, 1]
    assert (self.limit > 0).all()

    # 冻结 startup 阶段原始 PD 增益，避免被动态课程缩放重复计入 SimContext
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

    # 逐片段滑窗计算速度标签并生成 4 类语义分层掩码
    motion = runner.motion
    self.motion_cmd = runner.motion_cmd
    if self.group in ("I60", "I61", "I61B", "I62", "I62B", "I63", "I63B", "I64", "I64B", "I65", "I65B"):
      self.init_jog(runner)
      return
    vel = next(t for t in actor.task_specs if t.name == "velocity")
    cmd = vel.precompute_replay_goal(motion)
    motion.f45_still, self.gate, labels, self.forward = phase_labels(cmd, motion.motion_ends)
    bins = runner.motion_cmd.bin_count
    mid = ((torch.arange(bins, device=dev) + 0.5) * (len(labels) - 2) / bins).long()
    self.bin_labels = labels[mid]
    # 改 1：重平衡为 14% 稳定站立 / 18% 起停过渡 / 50% 常速快走 / 18% 全向与其他
    self.proportions = cmd.new_tensor([0.14, 0.18, 0.50, 0.18])
    self.onehot = torch.nn.functional.one_hot(self.bin_labels, 4).float()
    assert (self.onehot.sum(0) > 0).all()
    self.labels = labels
    self.samples = cmd.new_zeros(4)
    self.stage = -1
    self.current_lr = LR_SCHEDULE[0][1]
    print(
      "[4.6]",
      self.group,
      "S/L",
      self.stand,
      self.load,
      "seed",
      cfg.f46_seed,
      "proportions",
      self.proportions.tolist(),
      "noise",
      cfg.tasks.velocity.command_noise,
      "lr0",
      self.current_lr,
      flush=True,
    )

  def weights(self, probs: torch.Tensor) -> torch.Tensor:
    """在四类语义分组间强制维持 [0.14, 0.18, 0.50, 0.18] 配比，组内沿用自适应权重。"""
    mass = (self.onehot * probs[:, None]).sum(0)
    return probs * (self.proportions / mass.clamp_min(1e-12))[self.bin_labels]

  def curriculum(self, step: int) -> None:
    """50k 紧凑动力学课程：1k / 12k / 22k / 30k 分四步引入髋膝、腰 Pitch 与双踝偏移。"""
    progress = step * 250 if self.smoke else step
    stage = sum(progress >= t for t in (1000, 12000, 22000, 30000))
    if stage == self.stage:
      return
    self.stage = stage
    self.leg_levels = self.spec.raw.new_tensor([1.0, 0.85, 0.75, 0.65, 0.58][: stage + 1])
    self.waist_levels = self.spec.raw.new_tensor([1.0, 0.90, 0.82, 0.75, 0.75][: stage + 1])
    print(
      "[4.6] curriculum",
      step,
      "leg=",
      self.leg_levels.tolist(),
      "waist=",
      self.waist_levels.tolist(),
      flush=True,
    )

  def maybe_update_lr(self, step: int, policy_learner) -> None:
    """按分阶段余弦表同步更新 Adam 与 Muon 的 Actor 学习率。"""
    target_lr = actor_lr_for(step, smoke=self.smoke)
    if target_lr != self.current_lr:
      self.current_lr = target_lr
      policy_learner.set_actor_lr(target_lr)
      print(f"[4.6] actor_lr -> {target_lr:.2e} at step {step}", flush=True)

  def reset(self, done: torch.Tensor) -> None:
    """回合边界采样动力学条件：保持 50% 完全标称，逐步混入单因素与组合压力。"""
    raw = self.spec.raw
    u, v, w, z = torch.rand(4, len(raw), device=raw.device)
    leg_scale = self.leg_levels[(u * len(self.leg_levels)).long()]
    waist_scale = self.waist_levels[(z * len(self.waist_levels)).long()]
    # 50% 标称保持（w < 0.50），避免低出力过度稀释标称行走速度
    leg_scale = torch.where(w < 0.50, 1.0, leg_scale)
    waist_scale = torch.where(w < 0.50, 1.0, waist_scale)

    # 双踝偏移按阶段渐进拓宽：±0.01 -> +0.020 -> +0.025 -> +0.035 rad（仍留 +0.05 作 OOD 回归）
    offset = (v * 2.0 - 1.0) * 0.01
    if self.stage == 2:
      offset = torch.where(v > 0.80, 0.020, offset)
    elif self.stage == 3:
      offset = torch.where(v > 0.78, 0.025, offset)
    elif self.stage >= 4:
      offset = torch.where(v > 0.85, 0.035, torch.where(v > 0.70, 0.025, offset))
    # 保证纯标称与仅出力/仅踝偏单因素样本共存
    offset = torch.where((w < 0.30) | (w > 0.80) | (self.stage == 0), 0.0, offset)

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

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    feet, vel = self.feet, body[2]
    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    swing = (ref_v > 0.25) & ((ref_z - ref_z.amin(-1, keepdim=True)) > 0.015)
    support = (ref_v < 0.01) & (ref_z < 0.055)
    speed = vel[:, feet, :2].square().sum(-1)
    clearance = toe.minimum(heel)
    drag = (0.01 - toe).relu() * speed
    gait = self.forward[frames] * (
      swing * (80.0 * (0.022 - clearance).relu().square() + 1.5 * drag)
      + support * 0.06 * speed
    ).sum(-1)
    return gait, ()

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    """计算 4.6 可微奖励惩罚（G 防拖地 + 强化 S 站稳 + 混合一二阶 L 负载）。"""
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)

    # 1. 强化版站稳惩罚 S（由门控 gate 控制，起步立即解除，停步留 0.5 s 补步缓冲）
    # 注意：lumbar_pitch_link 零位局部坐标系为 X=前、Y=上、Z=右，
    # 因此世界 Z 轴投影到局部 X/Z 分量（rot[..., 2, 0] / rot[..., 2, 2]）分别对应前倾与侧倾（直立时均为 0）。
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

    # 2. 防拖地与支撑滑移惩罚 G（沿用 4.5 已验证公式）
    gait, details = self.gait_penalty(frames, body, reference, after, toe, heel)

    # 3. 修正量级的八髋膝负载惩罚 L：0.68x (88.4 N·m) 起罚 + 一阶/二阶混合
    gains = self.ctx.mean + ctx * self.ctx.scale
    target = self.dyn.proc(executed)[:, self.legs].clamp(
      self.bounds[:, 0], self.bounds[:, 1]
    )
    tau = self.kp * gains[:, self.kcol] * (target - q[:, self.legs])
    tau = tau - self.kd * gains[:, self.dcol] * dq[:, self.legs]
    excess = (tau.abs() / self.limit - 0.68).relu()
    mix = excess + 4.0 * excess.square()
    overload = 8.0 * mix.amax(-1) + 4.0 * mix.mean(-1)

    stats = torch.stack(
      [gait.mean(), stable.mean(), overload.mean(), tau.abs().amax(), self.gate[frames].mean(), *details]
    ).detach()
    return gait + self.stand * stable + self.load * overload, stats


__all__ = [
  "GROUPS",
  "LR_SCHEDULE",
  "OutputSpec46",
  "Walk46",
  "actor_lr_for",
  "allocate_fields",
  "check_frozen",
  "configure",
  "load_actor",
  "load_world",
]
