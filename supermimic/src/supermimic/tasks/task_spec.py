"""Per-task specs for the multi-encoder actor.

A ``TaskSpec`` bundles everything needed to route one task through the actor:
the goal width and two pure functions that turn either a motion clip
(training) or a user-supplied command (inference) into the ``goal_obs``
tensor the encoder consumes. Reward is motion-tracking for every
task and lives in the WM env, not here.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse
from tensordict import TensorDict

from supermimic.representations import actor_goal_dim

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.representations import StateRepresentation


@dataclass(frozen=True)
class ContinuousGoalSpec:
  """Slider control for one raw-goal dim (viewer UI)."""

  name: str
  min: float
  max: float
  step: float
  default: float


@dataclass(frozen=True)
class DiscreteGoalSpec:
  """Dropdown control for one raw-goal dim with a fixed value set."""

  name: str
  choices: tuple[float, ...]
  default: float


type GoalSpec = ContinuousGoalSpec | DiscreteGoalSpec


ExtractFromMotion = Callable[["MotionLoader", torch.Tensor, torch.Tensor], torch.Tensor]
BuildInferenceGoalObs = Callable[[torch.Tensor], torch.Tensor]
PrecomputeReplayGoal = Callable[["MotionLoader"], torch.Tensor]


@dataclass(frozen=True)
class TaskSpec:
  """Contract for one task slot of the multi-encoder actor."""

  name: str
  goal_dim: int
  extract_training_goal: ExtractFromMotion
  goal_specs: tuple[GoalSpec, ...] = ()
  build_inference_goal_obs: BuildInferenceGoalObs | None = None
  raw_goal_dim: int = 0
  precompute_replay_goal: PrecomputeReplayGoal | None = None
  """Optional noise-free per-frame command table for ONNX-export sanity
  checks and viewer replay mode. Returns shape ``(num_frames, raw_goal_dim)``."""


def build_actor_obs_td(
  goals_by_name: dict[str, torch.Tensor],
  history: torch.Tensor,
  critic: torch.Tensor | None = None,
) -> TensorDict:
  """``history`` (B, H, obs_dim) (+ optional ``critic``) plus one ``goal_<name>``
  key per task. The newest frame ``history[:, -1]`` is the current obs."""
  obs: dict[str, torch.Tensor] = {"history": history}
  if critic is not None:
    obs["critic"] = critic
  obs.update({f"goal_{name}": goal for name, goal in goals_by_name.items()})
  return TensorDict(obs, batch_size=[history.shape[0]], device=history.device)


def make_motion_task(representation: "StateRepresentation", num_goals: int) -> TaskSpec:
  """Motion-tracking task: goal is the full motion target (actor side)."""

  def extract(motion, motion_times, aux_state):
    _, actor_goal = representation.compute_wm_goal(motion, motion_times, aux_state)
    return actor_goal

  return TaskSpec(
    name="motion",
    goal_dim=actor_goal_dim(num_goals),
    extract_training_goal=extract,
  )


def make_velocity_task(
  lin_vel_x_range: tuple[float, float],
  lin_vel_y_range: tuple[float, float],
  ang_vel_z_range: tuple[float, float],
  window_frames: int,
  command_noise: tuple[float, float, float],
  device: str = "cpu",
  run_mode: bool = False,
) -> TaskSpec:
  """Velocity-command task: 3D body-frame ``[vx_b, vy_b, wz_b]``.

  Matches mjlab's velocity-tracking command convention: linear x/y in the
  root body frame, yaw rate about the body z-axis. At training time the
  command is projected from the motion's root velocity into the body frame
  and perturbed by fresh per-step uniform noise (``command_noise``,
  per-axis half-width) clamped to the configured ranges; at inference time
  the slider widgets supply it directly.

  ``window_frames`` controls a centered mean over N motion frames around
  ``t`` (``0`` or ``1`` = raw instantaneous). The reference motion is
  known offline, so there is no causality constraint — centering avoids
  the ~N/2 * dt lag a causal window would introduce. The window clamps to
  the concatenated motion array (not per clip), so frames within ~N/2 of a
  clip boundary average in a neighbouring clip's velocity.
  """
  lo = torch.tensor(
    [lin_vel_x_range[0], lin_vel_y_range[0], ang_vel_z_range[0]], device=device
  )
  hi = torch.tensor(
    [lin_vel_x_range[1], lin_vel_y_range[1], ang_vel_z_range[1]], device=device
  )
  noise_half = torch.tensor(command_noise, device=device)

  def _clamp(cmd):
    return torch.clamp(cmd, lo.to(cmd.device), hi.to(cmd.device))

  def _centered_mean(track, motion_times, motion_ends):
    if window_frames <= 1:
      return track[motion_times]
    half = window_frames // 2
    # 按 motion_ends 严格将居中滑窗钳制在当前 clip [clip_start, clip_end] 内部，
    # 彻底消除短片段拼接后的跨 clip 速度标签污染（纯张量，兼容 CUDA Graph）。
    clip_idx = torch.searchsorted(motion_ends, motion_times, right=True).clamp(
      max=motion_ends.numel() - 1
    )
    clip_end = motion_ends[clip_idx] - 1
    prev_idx = (clip_idx - 1).clamp(min=0)
    clip_start = torch.where(
      clip_idx > 0, motion_ends[prev_idx], torch.zeros_like(clip_end)
    )
    offsets = (
      torch.arange(window_frames, device=motion_times.device, dtype=motion_times.dtype)
      - half
    )
    idx = (motion_times.unsqueeze(-1) + offsets).clamp(
      min=clip_start.unsqueeze(-1), max=clip_end.unsqueeze(-1)
    )
    return track[idx].mean(dim=1)

  def _body_frame_cmd(motion, times, quat):
    v_b = quat_apply_inverse(
      quat, _centered_mean(motion.root_lin_vel_w, times, motion.motion_ends)
    )
    w_b = quat_apply_inverse(
      quat, _centered_mean(motion.root_ang_vel_w, times, motion.motion_ends)
    )
    return torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)

  def extract(motion, motion_times, aux_state):
    if run_mode or (
      hasattr(motion, "jog_commands") and motion.jog_commands.shape[-1] == 3
    ):
      return motion.jog_commands[motion_times]
    cmd = _body_frame_cmd(motion, motion_times, aux_state[:, 3:7])
    noise = (torch.rand_like(cmd) * 2 - 1) * noise_half.to(cmd.device)
    if hasattr(motion, "f45_still"):
      return _clamp((cmd + noise).masked_fill(motion.f45_still[motion_times, None], 0.))
    return _clamp(cmd + noise)

  def precompute_replay_goal(motion):
    """Project each frame's centered-mean world velocity into the body frame
    using the motion's reference root quat (on-manifold assumption); no noise
    added, but cfg range clamping is preserved so the encoder sees the same
    value distribution as training.
    """
    if run_mode or (
      hasattr(motion, "jog_commands") and motion.jog_commands.shape[-1] == 3
    ):
      return motion.jog_commands
    device = motion.root_lin_vel_w.device
    times = torch.arange(motion.root_lin_vel_w.shape[0], device=device)
    cmd = _body_frame_cmd(motion, times, motion.root_quat_w)
    return _clamp(cmd)

  return TaskSpec(
    name="velocity",
    goal_dim=4 if run_mode else 3,
    extract_training_goal=extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", *lin_vel_x_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", *lin_vel_y_range, step=0.1, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", *ang_vel_z_range, step=0.1, default=0.0),
    ) + ((DiscreteGoalSpec("Run mode", (0., 1.), default=0.),) if run_mode else ()),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=4 if run_mode else 3,
    precompute_replay_goal=precompute_replay_goal,
  )


# 速度指令范围档位（通过环境变量 SM_VEL_RANGE 选择）：
# - wide：原始宽范围，适合高动态多动作全集；
# - conservative：G1 walk_only 保守范围（vx [-0.3, 1.1], vy [-0.2, 0.2]）；
# - f1_walk：适配 F1 walk_pure_v0 实测机体系速度分布（vx p1..p99=-0.70..+1.25,
#   vy p1..p99=-0.47..+0.51, wz p5..p95=-1.45..+1.35），消除 conservative 边界
#   clamp 堆积引起的后退/侧移 1.7-2.7x 过冲，同时收紧命令噪声提升线性跟速精度。
_VEL_PROFILE = os.environ.get("SM_VEL_RANGE", "wide").lower()
if _VEL_PROFILE in ("conservative", "narrow", "tight"):
  _VEL_X_RANGE = (-0.3, 1.1)
  _VEL_Y_RANGE = (-0.2, 0.2)
  _VEL_WZ_RANGE = (-2.0, 2.0)
  _VEL_NOISE = (0.25, 0.1, 0.4)
elif _VEL_PROFILE == "f1_walk":
  _VEL_X_RANGE = (-0.7, 1.1)
  _VEL_Y_RANGE = (-0.5, 0.5)
  _VEL_WZ_RANGE = (-2.0, 2.0)
  # 回调 vx/wz 噪声至 (0.08, 0.03, 0.20)（4.3 已验证可兼顾低速跟速邻域平滑与慢侧移双破冰）
  _VEL_NOISE = (0.08, 0.03, 0.20)
elif _VEL_PROFILE == "f1_run":
  # 适配实验五 walk_run_v0.1（0 -> 2.3 m/s 走跑一体，上限 2.35 留 0.05 余量防边界 clamp）
  _VEL_X_RANGE = (-0.6, 2.35)
  _VEL_Y_RANGE = (-0.5, 0.5)
  _VEL_WZ_RANGE = (-2.0, 2.0)
  _VEL_NOISE = (0.08, 0.03, 0.18)
else:
  _VEL_X_RANGE = (-1.5, 1.5)
  _VEL_Y_RANGE = (-0.5, 0.5)
  _VEL_WZ_RANGE = (-3.14, 3.14)
  _VEL_NOISE = (0.5, 0.5, 0.785)


@dataclass(frozen=True)
class VelocityTaskCfg:
  """Body-frame velocity-command task."""

  lin_vel_x_range: tuple[float, float] = _VEL_X_RANGE
  lin_vel_y_range: tuple[float, float] = _VEL_Y_RANGE
  ang_vel_z_range: tuple[float, float] = _VEL_WZ_RANGE
  run_mode: bool = False
  window_frames: int = 25
  """Centered-mean window over motion-velocity command. 0/1 = raw instantaneous."""
  command_noise: tuple[float, float, float] = _VEL_NOISE
  """Uniform noise half-width per axis (lin_x, lin_y, ang_z) added to the
  velocity command each step, then clamped to the configured ranges."""


@dataclass(frozen=True)
class TasksCfg:
  """Per-task hyperparameters. Field order defines slot block ordering."""

  velocity: VelocityTaskCfg = field(default_factory=VelocityTaskCfg)


def resolve_task_specs(
  tasks: TasksCfg,
  representation: "StateRepresentation",
  num_goals: int,
  device: str = "cpu",
) -> list[TaskSpec]:
  return [
    make_motion_task(representation, num_goals),
    make_velocity_task(
      tasks.velocity.lin_vel_x_range,
      tasks.velocity.lin_vel_y_range,
      tasks.velocity.ang_vel_z_range,
      tasks.velocity.window_frames,
      tasks.velocity.command_noise,
      device,
      tasks.velocity.run_mode,
    ),
  ]
