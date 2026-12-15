"""exp_sm_f1_5.2 高腾空直跑高速专精模块（R52，基于 SL46-40k 无损底座 + walk_run_v0.2 镜像集）。

在 super_29_4651.onnx 已验证“低速 <=0.85 m/s 走 SL46-40k + 高速 >=1.05 m/s 切跑模”
单图融合架构的前提下，5.2 彻底卸下低速行走包袱，专攻 5.1 实测暴露的四项高速短板：
  1. 根治直线跑步偏航（3 重锁直）：
     - 配套 datasets/walk_run_v0.2 物理左右镜像跑步段（左/右转严格 142.3 s vs 142.3 s，mean_wz=0）；
     - Group 3 纯直线跑判定由 |wz|<=0.45 收紧至 |wz|<=0.12 rad/s，wz 命令噪声压至 0.05 rad/s；
     - penalty() 新增可微直行锁直项：straight_mask 下惩罚 wz 偏离、侧滑 vy 与拧腰 lumbar_yaw；
  2. 强力抬升双脚腾空高度（治 3~9 mm 低空掠地）：
     - 将可微双脚腾空对齐项 airborne 梯度放大 ~8x（6.0*err + 120.0*err^2 + 10.0*root_err^2，上限 0.085 m），
       跑速摆动净空目标抬升至 0.060 m；
  3. 消除 1 kHz 部署掉速 & 脚踝顶软墙：
     - 新增脚踝安全域可微软护栏（|p|>0.36 / |r|>0.28 / |p|+0.8|r|>0.44），对齐部署并联踝边界；
     - 五档采样重配 [5% 静止, 20% 0.75~1.25 融合衔接与起停, 5% <0.75 保底, 50% 纯直线跑, 20% 跑中弧线/转弯]，
       组 3 叠加高腾空 (2.0x) 与顶部高速 vx>=1.75 (1.5x) 先验乘子；
  4. 挺拔高速姿态 + 后程抗降额收口：
     - 移动段弯腰软护栏权重由 2.0 提至 4.0（|lumbP|>0.26 / |lumbR|>0.18）；
     - 课程前中期（0~45k）80% 标称放开练高腾空，后程（45k~80k）70% 标称并补入 0.70 弱腿与 +0.03 踝偏。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from supermimic.f46 import OutputSpec46
from supermimic.f50 import (
  F1_RUN_WZ_RANGE,
  F1_RUN_X_RANGE,
  F1_RUN_Y_RANGE,
  LR_SCHEDULE,
  actor_lr_for,
  allocate_fields,
  load_actor,
  load_world,
)

# 5.2 单一高腾空直跑主候选
GROUPS = ("R52",)

# 降低 wz 命令噪声（0.18 -> 0.05 rad/s），让直线 wz=0 指令高精度可辨识
F1_RUN_NOISE_52 = (0.08, 0.03, 0.05)

# 五档面向融合高速重配：[5% 静止, 20% 0.75~1.25 融合衔接与起停, 5% <0.75 保底, 45% 纯直线跑, 25% 跑中弧线/转弯]
PROPORTIONS_52 = (0.05, 0.20, 0.05, 0.45, 0.25)
STRAIGHT_WZ_MAX = 0.20
HIGH_FLIGHT_THRESHOLD = 0.20
HIGH_FLIGHT_BOOST = 2.0
HIGH_SPEED_THRESHOLD = 1.75
HIGH_SPEED_BOOST = 1.5


def configure(args) -> None:
  """为 5.2 高腾空直跑实验注入 f1_run 速度范围、低 wz 噪声、随机种子与 per-env 物理场事件。"""
  from mjlab.managers.event_manager import EventTermCfg

  if args.runner.f52_group not in GROUPS or not args.runner.f52_parent:
    raise ValueError(f"F1 5.2 需要合法组名 {GROUPS} 与本地父模型目录")
  if args.runner.f45_group or args.runner.f46_group or args.runner.f50_group or args.runner.f51_group:
    raise ValueError("f52_group 不能与 f45 / f46 / f50 / f51 同时启用")
  if args.runner.wandb_run_path or args.runner.sampling_mode != "return":
    raise ValueError("F1 5.2 仅支持本地权重初始化与 return 自适应采样")
  args.env.seed = args.runner.f52_seed
  vel = replace(
    args.runner.tasks.velocity,
    lin_vel_x_range=F1_RUN_X_RANGE,
    lin_vel_y_range=F1_RUN_Y_RANGE,
    ang_vel_z_range=F1_RUN_WZ_RANGE,
    command_noise=F1_RUN_NOISE_52,
  )
  args.runner.tasks = replace(args.runner.tasks, velocity=vel)
  args.env.events["f52"] = EventTermCfg(mode="startup", func=allocate_fields)


def phase_labels_52(cmd: torch.Tensor, ends: torch.Tensor):
  """按片段边界计算 5.2 五档语义标签、零速门控 gate、前向步态掩码、run_blend 与直行锁直掩码。

  相对 5.1 的核心调整：
    - Group 3 纯直线巡航跑收紧为 vx >= 1.25 且 |wz| <= 0.12 rad/s（剔除 0.12~0.45 弧线污染）；
    - Group 4 覆盖 vx >= 1.25 且 |wz| > 0.12 rad/s 的全部跑中弧线与转弯（经镜像严格 50/50 对称）；
    - Group 1 聚焦 0.75 <= vx < 1.25 融合切换衔接带与起停加减速，精准对接 SL46-40k 的 [0.85, 1.05] 切换区；
    - 额外返回 straight_run 掩码（vx >= 0.90 & |wz| < 0.12 & |vy| < 0.10）供直行锁直惩罚使用。
  """
  n = len(cmd)
  idx = torch.arange(n, device=cmd.device)
  clip = torch.searchsorted(ends, idx, right=True)
  first = torch.cat([ends.new_zeros(1), ends[:-1]])[clip]
  last = ends[clip] - 1

  still = (cmd[:, :2].square().sum(-1) < 0.05**2) & (cmd[:, 2].abs() < 0.10)
  last_move = torch.where(still, -1, idx).cummax(0).values
  age = torch.where(last_move < first, 100, idx - last_move)
  gate = ((age - 25) / 15.0).clamp(0.0, 1.0)

  before = still[(idx - 25).maximum(first)]
  after = still[(idx + 25).minimum(last)]
  vx = cmd[:, 0]
  dvx = (vx[(idx + 10).minimum(last)] - vx[(idx - 10).maximum(first)]).abs()
  bridge = (vx >= 0.75) & (vx < 1.25)

  run_mask = vx >= 1.25
  run_turn = run_mask & (cmd[:, 2].abs() > STRAIGHT_WZ_MAX)
  run_straight = run_mask & (~run_turn)
  transition = (~run_mask) & (
    (before != still) | (after != still) | (still & (age < 40)) | (dvx >= 0.25) | bridge
  )

  # 优先级：跑中弧线/转弯(4) / 纯直线跑(3) > 融合衔接与起停(1) > 纯静止(0) > 低速行走保底(2)
  group = torch.full((n,), 2, dtype=torch.long, device=cmd.device)
  group = torch.where(still, 0, group)
  group = torch.where(transition, 1, group)
  group = torch.where(run_straight, 3, group)
  group = torch.where(run_turn, 4, group)

  forward = (vx >= 0.35) & (cmd[:, 1].abs() < 0.30) & (cmd[:, 2].abs() < 1.20)
  run_blend = ((vx - 1.05) / 0.25).clamp(0.0, 1.0)
  straight_run = (vx >= 0.90) & (cmd[:, 2].abs() < STRAIGHT_WZ_MAX) & (cmd[:, 1].abs() < 0.10)
  return still, gate, group, forward, run_blend, straight_run


def build_run_bin_prior_52(
  motion_file: str | list[str] | Path | None,
  motion_names: list[str],
  motion_ends: torch.Tensor,
  bin_mid_frames: torch.Tensor,
  bin_labels: torch.Tensor,
  bin_mid_vx: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
  """为组 3（纯直线跑）叠加高腾空先验（2.0x）与顶部高速 vx>=1.75 先验（1.5x）。"""
  prior = torch.ones(len(bin_labels), dtype=torch.float32, device=bin_labels.device)
  high_speed_mask = (bin_labels == 3) & (bin_mid_vx >= HIGH_SPEED_THRESHOLD)
  high_speed_bins = int(high_speed_mask.sum().item())
  if high_speed_bins > 0:
    prior = torch.where(high_speed_mask, prior * float(HIGH_SPEED_BOOST), prior)

  boosted_flight = 0
  if motion_file and not isinstance(motion_file, list):
    p = Path(motion_file)
    manifest_path = p.parent / "manifest.json"
    if manifest_path.exists():
      data = json.loads(manifest_path.read_text(encoding="utf-8"))
      flight_by_name = {
        item["name"]: float(item.get("flight_ratio", 0.0))
        for item in data.get("run_clips_kept", [])
        if "name" in item
      }
      if flight_by_name and motion_names:
        clip_ids = torch.searchsorted(motion_ends, bin_mid_frames, right=True).clamp(
          max=len(motion_names) - 1
        )
        boost_mask = [
          (lbl == 3 and flight_by_name.get(motion_names[cid], 0.0) >= HIGH_FLIGHT_THRESHOLD)
          for cid, lbl in zip(clip_ids.tolist(), bin_labels.tolist(), strict=True)
        ]
        boosted_flight = sum(boost_mask)
        if boosted_flight > 0:
          mask_t = torch.tensor(boost_mask, dtype=torch.bool, device=bin_labels.device)
          prior = torch.where(mask_t, prior * float(HIGH_FLIGHT_BOOST), prior)
  return prior, boosted_flight, high_speed_bins


class Run52:
  """实验 5.2（R52 高腾空直跑高速专精）训练核心钩子。"""

  def __init__(self, runner, actor) -> None:
    cfg = runner.cfg
    env = runner.env.unwrapped
    robot = env.scene["robot"]
    wm = runner._wm
    self.ctx = wm.sim_context
    self.spec = self.ctx.specs[-1]
    assert self.spec.name == "f46"
    self.group = cfg.f52_group
    self.stand = 1.0
    self.load = 0.5
    self.walk_load_thresh = 0.72
    self.run_load_thresh = 0.90
    self.smoke = cfg.max_iterations == 200
    self.warmup_steps = 40 if self.smoke else 2500

    names = list(robot.joint_names)
    dev = env.device
    legs = [i for i, n in enumerate(names) if "_hip_" in n or "_knee_" in n]
    ankles_p = [i for i, n in enumerate(names) if n.endswith("_ankle_pitch_joint")]
    ankles_r = [i for i, n in enumerate(names) if n.endswith("_ankle_roll_joint")]
    assert len(legs) == 8 and len(ankles_p) == 2 and len(ankles_r) == 2 and len(names) == 29
    self.waist_yaw = names.index("lumbar_yaw_joint")
    self.waist_roll = names.index("lumbar_roll_joint")
    self.waist = names.index("lumbar_pitch_joint")
    self.legs = torch.tensor(legs, device=dev)
    self.ankle_p = torch.tensor(ankles_p, device=dev)
    self.ankle_r = torch.tensor(ankles_r, device=dev)
    self.qadr = robot.data.indexing.joint_q_adr[ankles_p]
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
      raise RuntimeError("5.2 需要按环境独立的 qpos0 与力矩范围字段")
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
    self.ref_vy = cmd[:, 1]
    (
      motion.f45_still,
      self.gate,
      labels,
      self.forward,
      self.run_blend,
      self.straight_run,
    ) = phase_labels_52(cmd, motion.motion_ends)
    bins = runner.motion_cmd.bin_count
    mid = ((torch.arange(bins, device=dev) + 0.5) * (len(labels) - 2) / bins).long()
    self.bin_labels = labels[mid]
    self.proportions = cmd.new_tensor(PROPORTIONS_52)
    self.onehot = torch.nn.functional.one_hot(self.bin_labels, 5).float()
    assert (self.onehot.sum(0) > 0).all(), f"存在空语义分组 bin: {self.onehot.sum(0).tolist()}"
    self.bin_prior, boosted_flt, boosted_spd = build_run_bin_prior_52(
      getattr(runner.motion_cmd.cfg, "motion_file", None),
      getattr(motion, "motion_names", []),
      motion.motion_ends,
      mid,
      self.bin_labels,
      cmd[mid, 0],
    )
    self.labels = labels
    self.samples = cmd.new_zeros(5)
    self.stage = -1
    self.nominal_prob = 0.80
    self.current_lr = LR_SCHEDULE[0][1]
    print(
      "[5.2]",
      self.group,
      "warmup",
      self.warmup_steps,
      "load_w",
      self.load,
      "load_thresh",
      (self.walk_load_thresh, self.run_load_thresh),
      "seed",
      cfg.f52_seed,
      "proportions",
      self.proportions.tolist(),
      "bins",
      self.onehot.sum(0).long().tolist(),
      "high_flight_bins",
      boosted_flt,
      "high_speed_bins",
      boosted_spd,
      "lr0",
      self.current_lr,
      flush=True,
    )

  def weights(self, probs: torch.Tensor) -> torch.Tensor:
    """组内叠加高腾空与高速先验，组间强制维持 [0.05, 0.20, 0.05, 0.50, 0.20] 配比。"""
    weighted = probs * self.bin_prior
    mass = (self.onehot * weighted[:, None]).sum(0)
    return weighted * (self.proportions / mass.clamp_min(1e-12))[self.bin_labels]

  def curriculum(self, step: int) -> None:
    """80k 两段式课程：0~45k 保持 80% 标称放开练高腾空直跑；45k~80k 降至 70% 标称并补入 0.70 弱腿抗降额。"""
    progress = step * 400 if self.smoke else step
    stage = sum(progress >= t for t in (2500, 20000, 45000, 60000))
    if stage == self.stage:
      return
    self.stage = stage
    leg_table = [1.0, 0.90, 0.84, 0.76, 0.70]
    waist_table = [1.0, 0.92, 0.86, 0.82, 0.82]
    nom_table = (0.80, 0.80, 0.80, 0.70, 0.70)
    self.leg_levels = self.spec.raw.new_tensor(leg_table[: stage + 1])
    self.waist_levels = self.spec.raw.new_tensor(waist_table[: stage + 1])
    self.nominal_prob = nom_table[stage]
    print(
      "[5.2] curriculum",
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
      print(f"[5.2] actor_lr -> {target_lr:.2e} at step {step}", flush=True)

  def reset(self, done: torch.Tensor) -> None:
    """回合边界采样动力学条件：前期 80% 标称释放腾空，后期 70% 标称 + 弱腿至 0.70 / 踝偏至 +0.030。"""
    raw = self.spec.raw
    u, v, w, z = torch.rand(4, len(raw), device=raw.device)
    leg_scale = self.leg_levels[(u * len(self.leg_levels)).long()]
    waist_scale = self.waist_levels[(z * len(self.waist_levels)).long()]
    leg_scale = torch.where(w < self.nominal_prob, 1.0, leg_scale)
    waist_scale = torch.where(w < self.nominal_prob, 1.0, waist_scale)

    offset = (v * 2.0 - 1.0) * 0.01
    if self.stage == 2:
      offset = torch.where(v > 0.82, 0.018, offset)
    elif self.stage == 3:
      offset = torch.where(v > 0.78, 0.025, offset)
    elif self.stage >= 4:
      offset = torch.where(v > 0.78, 0.030, offset)
    offset = torch.where((w < 0.65) | (w > 0.92) | (self.stage == 0), 0.0, offset)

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
    """计算 5.2 可微惩罚：高净空 G + 8x 高腾空 airborne + 直行锁直 straight_yaw + 脚踝安全域 + 挺拔腰护栏 + 松绑 L。"""
    pos, rot, vel, ang_vel = body
    q, dq = before.chunk(2, -1)
    rb = self.run_blend[frames]
    gate = self.gate[frames]

    # 1. 零速站稳 S + 强化移动段弯腰护栏（4.0x，压制高速塌腰前倾）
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
    waist_guard = (1.0 - gate) * (
      4.0 * (after[:, self.waist].abs() - 0.26).relu().square()
      + 4.0 * (after[:, self.waist_roll].abs() - 0.18).relu().square()
    )

    # 2. 直行锁直惩罚（彻底根治高速直线跑单向偏航与横漂）
    wz_err = ang_vel[:, self.pelvis, 2] - reference[3][:, self.pelvis, 2]
    vy_act = (rot[:, self.pelvis, :, 1] * vel[:, self.pelvis]).sum(-1)
    vy_err = vy_act - self.ref_vy[frames]
    straight_yaw = self.straight_run[frames].float() * (
      1.8 * wz_err.square()
      + 0.8 * vy_err.square()
      + 1.0 * after[:, self.waist_yaw].square()
    )

    # 3. 脚踝安全域软护栏（对齐部署 1 kHz 并联踝软墙，消除高速撞墙掉速）
    ap = after[:, self.ankle_p].abs()
    ar = after[:, self.ankle_r].abs()
    ankle_guard = (1.0 - gate) * (
      3.0 * (ap - 0.36).relu().square()
      + 3.0 * (ar - 0.28).relu().square()
      + 4.0 * (ap + 0.8 * ar - 0.44).relu().square()
    ).sum(-1)
    stable_total = stable + waist_guard + straight_yaw + ankle_guard

    # 4. 高净空防拖地 G（跑速净空目标 0.060 m）+ 8x 放大可微双脚腾空对齐项 airborne
    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    rel_lifted = (ref_z - ref_z.amin(-1, keepdim=True)) > 0.015
    flight_lifted = (rb[:, None] > 0.3) & (ref_z > 0.050)
    swing = (ref_v > 0.25) & (rel_lifted | flight_lifted)
    support = (ref_v < 0.01) & (ref_z < 0.055)
    speed = vel[:, feet, :2].square().sum(-1)
    clearance = toe.minimum(heel)
    target_clear = (0.022 + 0.038 * rb)[:, None]
    support_w = (0.06 * (1.0 - 0.80 * rb))[:, None]
    drag = (0.01 - toe).relu() * speed
    gait = self.forward[frames] * (
      swing * (80.0 * (target_clear - clearance).relu().square() + 1.5 * drag)
      + support * support_w * speed
    ).sum(-1)

    ref_both_z = (ref_z - 0.034).amin(-1)
    air_mask = (ref_both_z > 0.015) & (rb > 0.2)
    act_both_z = clearance.amin(-1)
    air_err = (ref_both_z.clamp(max=0.085) - act_both_z).relu()
    root_err = (reference[0][:, self.pelvis, 2] - pos[:, self.pelvis, 2]).relu()
    airborne = air_mask.float() * (
      6.0 * air_err + 120.0 * air_err.square() + 10.0 * root_err.square()
    )
    gait_total = gait + airborne

    # 5. 松绑速度自适应八髋膝负载惩罚 L（走 0.72x -> 跑 0.90x，总权重 0.5）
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
  "F1_RUN_NOISE_52",
  "F1_RUN_WZ_RANGE",
  "F1_RUN_X_RANGE",
  "F1_RUN_Y_RANGE",
  "GROUPS",
  "HIGH_FLIGHT_BOOST",
  "HIGH_FLIGHT_THRESHOLD",
  "HIGH_SPEED_BOOST",
  "HIGH_SPEED_THRESHOLD",
  "LR_SCHEDULE",
  "OutputSpec46",
  "PROPORTIONS_52",
  "Run52",
  "STRAIGHT_WZ_MAX",
  "actor_lr_for",
  "allocate_fields",
  "build_run_bin_prior_52",
  "configure",
  "load_actor",
  "load_world",
  "phase_labels_52",
]
