"""Opt-in F1 4.5 ablation. Shared curriculum, paired initialization and reward terms."""
from dataclasses import replace
from pathlib import Path

from mjlab.managers.event_manager import requires_model_fields

import torch

GROUPS = ("W0", "WS", "WL", "WSL")


def configure(args):
  from mjlab.managers.event_manager import EventTermCfg

  if args.runner.f45_group not in GROUPS or not args.runner.f45_parent:
    raise ValueError("F1 4.5 requires a group and a local parent")
  if args.runner.wandb_run_path or args.runner.sampling_mode != "return":
    raise ValueError("F1 4.5 requires local initialization and return sampling")
  args.env.seed = args.runner.f45_seed
  vel = replace(args.runner.tasks.velocity, command_noise=(0.05, 0.03, 0.15))
  args.runner.tasks = replace(args.runner.tasks, velocity=vel)
  args.env.events["f45"] = EventTermCfg(mode="startup", func=allocate_fields)


@requires_model_fields("actuator_forcerange", "qpos0")
def allocate_fields(env, env_ids):
  # Batched Warp model fields are allocated before CUDA graph capture.
  pass


class OutputSpec:
  name = "f45"
  dim = 2

  def bind(self, env):
    self.raw = torch.zeros(env.num_envs, 2, device=env.device)
    self.raw[:, 0] = 1.
    return [(0.58, 1.), (-0.01, 0.025)]

  def read(self, env):
    return self.raw


def load_world(wm, parent):
  bundle = torch.load(Path(parent) / "world_model.pt", map_location="cpu", weights_only=True)
  for name, old in bundle["sim_context"].items():
    torch.testing.assert_close(wm.sim_context.state_dict()[name][:-2].cpu(), old)
  state = bundle["dynamics"]
  for name in ("action_scale", "action_offset"):
    torch.testing.assert_close(getattr(wm.dynamics, name).cpu(), state[name])
  new = wm.dynamics.state_dict()
  changed = [k for k, v in state.items() if new[k].shape != v.shape]
  if len(changed) != 1 or not changed[0].startswith("mlp."):
    raise ValueError(f"Unexpected dynamics shapes: {changed}")
  key = changed[0]
  old = state[key]
  state[key] = torch.nn.functional.pad(old, (0, 2))
  wm.dynamics.load_state_dict(state, strict=True)
  probe = torch.linspace(-1., 1., old.shape[1] * 8).reshape(8, -1)
  # Equal first pre-activations imply the same prediction for the unchanged MLP.
  torch.testing.assert_close(
    torch.nn.functional.pad(probe, (0, 2), value=1.) @ state[key].T,
    probe @ old.T, atol=1.e-5, rtol=1.e-5)
  print(f"[4.5] {key} {list(old.shape)} -> {list(state[key].shape)}, new columns zero")


def load_actor(actor, parent):
  state = torch.load(Path(parent) / "actor.pt", map_location="cpu", weights_only=True)
  actor.load_state_dict(state, strict=True)
  for key, value in actor.state_dict().items():
    torch.testing.assert_close(value.cpu(), state[key], atol=0, rtol=0)
  print("[4.5] strict actor + motion/velocity/history normalizers verified")


def phase_labels(cmd, ends):
  """Flags, delayed stand ramp and reset strata, clipped to each motion."""
  idx = torch.arange(len(cmd), device=cmd.device)
  clip = torch.searchsorted(ends, idx, right=True)
  first = torch.cat([ends.new_zeros(1), ends[:-1]])[clip]
  last = ends[clip] - 1
  still = (cmd[:, :2].square().sum(-1) < .05**2) & (cmd[:, 2].abs() < .10)
  last_move = torch.where(still, -1, idx).cummax(0).values
  age = torch.where(last_move < first, 100, idx - last_move)
  gate = ((age - 25) / 15.).clamp(0., 1.)
  before = still[(idx - 25).maximum(first)]
  after = still[(idx + 25).minimum(last)]
  transition = (before != still) | (after != still) | (still & (age < 40))
  forward = (cmd[:, 0] >= .35) & (cmd[:, 1].abs() < .25) & (cmd[:, 2].abs() < .5)
  group = torch.where(transition, 1, torch.where(still, 0, torch.where(forward, 2, 3)))
  return still, gate, group, forward


class Walk45:
  def __init__(self, runner, actor):
    cfg = runner.cfg
    env = runner.env.unwrapped
    robot = env.scene["robot"]
    wm = runner._wm
    self.ctx = wm.sim_context
    self.spec = self.ctx.specs[-1]
    assert self.spec.name == "f45"
    self.group = cfg.f45_group
    self.stand = float(self.group in ("WS", "WSL"))
    self.load = float(self.group in ("WL", "WSL"))
    self.smoke = cfg.max_iterations == 200
    names = list(robot.joint_names)
    dev = env.device
    legs = [i for i, n in enumerate(names) if "_hip_" in n or "_knee_" in n]
    ankles = [i for i, n in enumerate(names) if n.endswith("_ankle_pitch_joint")]
    assert len(legs) == 8 and len(ankles) == 2 and len(names) == 29
    self.waist = names.index("lumbar_pitch_joint")
    self.legs = torch.tensor(legs, device=dev)
    self.qadr = robot.data.indexing.joint_q_adr[ankles]
    self.model = env.sim.model
    self.qbase = self.model.qpos0[:, self.qadr].clone()
    ids = {j: c for act in robot.actuators for j, c in
           zip(act.target_ids.tolist(), act.global_ctrl_ids.tolist(), strict=True)}
    ctrls = [ids[j] for j in legs]
    self.ctrl = torch.tensor(ctrls, device=dev)
    self.gain = self.model.actuator_gainprm[:, self.ctrl, 0].clone()
    self.bias = self.model.actuator_biasprm[:, self.ctrl, 1:3].clone()
    self.force = self.model.actuator_forcerange[:, self.ctrl].clone()
    if self.qbase.shape[0] != env.num_envs or self.force.shape[0] != env.num_envs:
      raise RuntimeError("4.5 requires per-environment qpos0 and effort ranges")
    torch.testing.assert_close(self.bias[..., 0], -self.gain)
    torch.testing.assert_close(self.force[..., 0], -self.force[..., 1])
    self.limit = self.force[0, :, 1]
    assert (self.limit > 0).all()
    pd = next(s for s in self.ctx.specs if s.name == "pd_gains_leg_lumbar")
    # This PD event is startup-only. Context retains the original PD gains.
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
    motion.f45_still, self.gate, labels, self.forward = phase_labels(cmd, motion.motion_ends)
    bins = runner.motion_cmd.bin_count
    mid = ((torch.arange(bins, device=dev) + .5) * (len(labels) - 2) / bins).long()
    self.bin_labels = labels[mid]
    self.proportions = cmd.new_tensor([.2, .2, .5, .1])
    self.onehot = torch.nn.functional.one_hot(self.bin_labels, 4).float()
    assert (self.onehot.sum(0) > 0).all()
    self.labels = labels
    self.samples = cmd.new_zeros(4)
    self.stage = -1
    print("[4.5]", self.group, "S/L", self.stand, self.load, "seed", cfg.f45_seed,
          "legs", [names[i] for i in legs], "limits", self.limit.tolist(),
          "strata", self.onehot.sum(0).tolist(), "noise", cfg.tasks.velocity.command_noise)

  def weights(self, probs):
    mass = (self.onehot * probs[:, None]).sum(0)
    return probs * (self.proportions / mass.clamp_min(1e-12))[self.bin_labels]

  def curriculum(self, step):
    progress = step * 400 if self.smoke else step
    stage = sum(progress >= t for t in (1000, 10000, 20000, 30000))
    if stage == self.stage:
      return
    self.stage = stage
    self.levels = self.spec.raw.new_tensor([1., .85, .75, .65, .58][:stage + 1])
    print("[4.5] curriculum", step, self.levels.tolist(), flush=True)

  def reset(self, done):
    # Changes only on episode boundaries. Always preserve nominal and single-factor cases.
    raw = self.spec.raw
    u, v, w = torch.rand(3, len(raw), device=raw.device)
    level = self.levels[(u * len(self.levels)).long()]
    level = torch.where(w < .4, 1., level)
    offset = (v * 2. - 1.) * .01
    if self.stage >= 4:
      offset = torch.where(v > .8, .025, offset)
    offset = torch.where((w < .2) | (w > .75) | (self.stage == 0), 0., offset)
    raw.copy_(torch.where(done.bool().view(-1, 1), torch.stack([level, offset], -1), raw))
    scale = raw[:, :1]
    # For positive s, clip(s*PD, +/-s*limit) == s*clip(PD, +/-limit).
    self.model.actuator_gainprm[:, self.ctrl, 0] = self.gain * scale
    self.model.actuator_biasprm[:, self.ctrl, 1:3] = self.bias * scale[..., None]
    self.model.actuator_forcerange[:, self.ctrl] = self.force * scale[..., None]
    self.model.qpos0[:, self.qadr] = self.qbase + raw[:, 1:]
    sampled = self.labels[self.motion_cmd.time_steps]
    self.samples.scatter_add_(0, sampled, done.float().reshape(-1))

  def penalty(self, frames, body, reference, before, after, executed, ctx):
    pos, rot, vel, _ = body
    q, dq = before.chunk(2, -1)
    # FK uses z-up feet; the lumbar pitch link's local X is forward.
    xy = vel[:, 0, :2].square().sum(-1)
    lean = rot[:, self.torso, 2, 0].square()
    waist = after[:, self.waist].square()
    feet = self.feet
    rz = rot[:, feet, 2]
    base = pos[:, feet, 2] - .034 * rz[..., 2]
    toe = base + .10 * rz[..., 0]
    heel = base - .09 * rz[..., 0]
    lifted = (heel - toe).amin(-1).sub(.01).relu()
    stable = self.gate[frames] * (.5 * xy + 1.5 * lean + waist + 40. * lifted.square())
    ref_v = reference[2][:, feet, :2].square().sum(-1)
    ref_z = reference[0][:, feet, 2]
    swing = (ref_v > .25) & ((ref_z - ref_z.amin(-1, keepdim=True)) > .015)
    support = (ref_v < .01) & (ref_z < .055)
    speed = vel[:, feet, :2].square().sum(-1)
    clearance = toe.minimum(heel)
    drag = (.01 - toe).relu() * speed
    gait = self.forward[frames] * (
      swing * (80. * (.022 - clearance).relu().square() + 1.5 * drag)
      + support * .06 * speed
    ).sum(-1)
    gains = self.ctx.mean + ctx * self.ctx.scale
    target = self.dyn.proc(executed)[:, self.legs].clamp(
      self.bounds[:, 0], self.bounds[:, 1])
    tau = self.kp * gains[:, self.kcol] * (target - q[:, self.legs])
    tau = tau - self.kd * gains[:, self.dcol] * dq[:, self.legs]
    excess = (tau.abs() / self.limit - .75).relu().square()
    overload = 2. * (excess.amax(-1) + excess.mean(-1))
    stats = torch.stack([gait.mean(), stable.mean(), overload.mean(),
                         tau.abs().amax(), self.gate[frames].mean()]).detach()
    return gait + self.stand * stable + self.load * overload, stats


def check_frozen(actor, log_dir):
  initial = torch.load(log_dir / "actor_initial.pt", map_location="cpu", weights_only=True)
  for key, value in actor.state_dict().items():
    torch.testing.assert_close(value.cpu(), initial[key], atol=0, rtol=0)
  print("[4.5] actor and normalizers unchanged during warmup", flush=True)
