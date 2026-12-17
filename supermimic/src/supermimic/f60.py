"""6.0-I. Stand and in-place jogging with an explicit binary command."""

from dataclasses import replace
from pathlib import Path

import torch
from supermimic.jog60_gait import JogGait
from supermimic.f46 import Walk46, allocate_fields
from supermimic.jog60_data import balance, expand_actor, labels, reset_table


def configure(args):
  from mjlab.managers.event_manager import EventTermCfg

  cfg = args.runner
  if any(getattr(cfg, f"f{i}_group") for i in (45, 46, 50, 51, 52)):
    raise ValueError("6.0-I cannot be combined with earlier experiments")
  if (
    cfg.wandb_run_path
    or cfg.sampling_mode != "return"
    or cfg.history_length != 5
    or cfg.actor_obs != "proprio"
  ):
    raise ValueError("6.0-I requires local SL46, return sampling and 5-frame proprio")
  args.env.seed = cfg.f60_seed
  vel = replace(cfg.tasks.velocity, command_noise=(0.0, 0.0, 0.0), run_mode=True)
  cfg.tasks = replace(cfg.tasks, velocity=vel)
  args.env.events["f46"] = EventTermCfg(mode="startup", func=allocate_fields)


def load_actor(actor, parent):
  state = torch.load(
    Path(parent) / "actor_0040000.pt", map_location="cpu", weights_only=True
  )
  actor.load_state_dict(expand_actor(state), strict=True)


class Jog60(JogGait, Walk46):
  def init_jog(self, runner):
    motion = runner.motion
    path = Path(self.motion_cmd.cfg.motion_file)
    self.labels, source, self.support, self.gate = labels(path, motion)
    self.forward = self.labels != 0
    self.groups, self.targets, self.bin_labels = reset_table(
      self.labels, source, self.motion_cmd.bin_count, motion.motion_ends
    )
    self.init_geometry(runner.env.unwrapped.sim.mj_model, motion)
    self.samples = self.gate.new_zeros(4)
    self.stage = -1
    self.current_lr = 6e-5
    self.proportions = self.targets[0].clone()
    print("[6.0-I] reset counts = stand/start/jog/stop, 469 -> 29", flush=True)

  def weights(self, probs):
    return balance(probs, self.groups, self.proportions)

  def curriculum(self, step):
    super().curriculum(step)
    progress = step * 250 if self.smoke else step
    self.period = int(progress >= 10000) + int(progress >= 40000)
    self.proportions.copy_(self.targets[self.period])

  def maybe_update_lr(self, step, policy_learner):
    lr = (6e-5, 4e-5, 2e-5)[self.period]
    if lr != self.current_lr:
      self.current_lr = lr
      policy_learner.set_actor_lr(lr)
      print(
        "[6.0-I]", step, "lr", lr, "reset", self.proportions.view(-1, 4).sum(0).tolist()
      )
