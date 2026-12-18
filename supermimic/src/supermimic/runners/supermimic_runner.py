from __future__ import annotations

import math
import os
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import torch
import tyro
import wandb
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import StateRepresentation, create_representation
from supermimic.runners.exporter import export_actor_as_onnx
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import download_model_dir, log_model_artifact

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg:
  f45_group: str = ""
  f45_parent: str = ""
  f45_seed: int = 17
  f60_parent: str = ""
  f60_seed: int = 17
  f61_group: str = ""
  f61_seed: int = 17
  f61b_group: str = ""
  f61b_seed: int = 17
  f62_group: str = ""
  f62_seed: int = 17
  f62b_group: str = ""
  f62b_seed: int = 17
  f63_group: str = ""
  f63_seed: int = 17
  f63b_group: str = ""
  f63b_seed: int = 17
  f64_group: str = ""
  f64_seed: int = 17
  f64b_group: str = ""
  f64b_seed: int = 17
  f65_group: str = ""
  f65_seed: int = 17
  f65b_group: str = ""
  f65b_parent: str = ""
  f65b_parent_step: int = 0
  f65b_seed: int = 17
  f46_group: str = ""
  f46_parent: str = ""
  f46_seed: int = 17
  f50_group: str = ""
  f50_parent: str = ""
  f50_parent_step: int = 0
  f50_seed: int = 17
  f51_group: str = ""
  f51_parent: str = ""
  f51_parent_step: int = 0
  f51_seed: int = 17
  f52_group: str = ""
  f52_parent: str = ""
  f52_parent_step: int = 0
  f52_seed: int = 17
  wandb_project: str = "supermimic"
  run_name: str | None = None
  wandb_run_path: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(
    # Task-slot budget (must sum to 1.0). Overridable from the environment so a
    # downstream run only needs SM_MIX_VELOCITY=0.5 instead of editing this file.
    default_factory=lambda: {
      "motion": float(os.environ.get("SM_MIX_MOTION", 1.0)),
      "velocity": float(os.environ.get("SM_MIX_VELOCITY", 0.0)),
    }
  )
  """Fractional slot allocation per task. Must sum to 1.0."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)

  # F1 4.3 真机鲁棒项（IMU 静态偏置与因果延迟仅在 actor_obs='proprio' 时生效）
  # 按 real_data1210 硬地面实测回调：保留 pitch 3.5° 覆盖真机 +2.0°~+3.8° 静态俯仰零偏，
  # 收窄 roll 偏置、动作延迟概率与想象推扰强度，避免过度保守压低步态净空。
  imu_gravity_bias_deg: tuple[float, float] = (3.5, 1.5)
  """回合级静态重力旋转偏置半宽 (pitch_deg, roll_deg)，对抗前胸 IMU 安装零偏与腰部反算残差。"""
  imu_gyro_bias_radps: float = 0.03
  """回合级三轴陀螺仪静态零偏半宽 (rad/s)。"""
  action_delay_prob: float = 0.3
  """轨迹级 1 步（20 ms）动作延迟概率（0~1 步因果解耦延迟，不污染 World Model）。"""
  imagination_push_prob: float = 0.15
  """World Model 想象 rollout 期间施加单次轻量脉冲推扰的概率（不污染真实仿真 Buffer）。"""
  imagination_push_lin_vel: float = 0.12
  """想象期脉冲推扰的水平线速度半宽 Δv_b_xy (m/s)。"""
  imagination_push_ang_vel: float = 0.15
  """想象期脉冲推扰的角速度半宽 Δw_b (rad/s)。"""


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(
  cfg: SuperMimicRunnerCfg, env: RslRlVecEnvWrapper, device: str
) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def build_actor(
  cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> MultiEncoderAE:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
  ).to(device)


def load_wandb_checkpoint(wandb_run_path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from another W&B run's world-model bundle."""
  print(f"[INFO] Loading World Model from W&B: {wandb_run_path}")
  run = wandb.Api().run(wandb_run_path)
  wm.load_bundle(
    torch.load(download_model_dir(run) / "world_model.pt", map_location=device)
  )


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class SuperMimicRunner:
  """Trains the world model and the multi-encoder actor.

  Each task owns a contiguous slot of the env batch and its own goal encoder.
  All tasks share the motion-tracking reward.
  """

  cfg: SuperMimicRunnerCfg

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: SuperMimicRunnerCfg,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    if self.cfg.f65b_group:
      from supermimic.f65b import load_world
      load_world(wm, self.cfg.f65b_parent, self.cfg.f65b_parent_step or None)
    elif self.cfg.f65_group:
      print("[6.5] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f64b_group:
      print("[6.4b] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f64_group:
      print("[6.4] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f63b_group:
      print("[6.3b] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f63_group:
      print("[6.3] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f62b_group:
      print("[6.2b] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f62_group:
      print("[6.2] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f61b_group:
      print("[6.1b] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f61_group:
      print("[6.1] world model from scratch (no parent bundle)", flush=True)
    elif self.cfg.f45_group:
      from supermimic.f45 import load_world
      load_world(wm, self.cfg.f45_parent)
    elif self.cfg.f60_parent:
      from supermimic.f50 import load_world
      load_world(wm, self.cfg.f60_parent, 40000)
    elif self.cfg.f46_group:
      from supermimic.f46 import load_world
      load_world(wm, self.cfg.f46_parent)
    elif self.cfg.f50_group:
      from supermimic.f50 import load_world
      load_world(wm, self.cfg.f50_parent, self.cfg.f50_parent_step or None)
    elif self.cfg.f51_group:
      from supermimic.f51 import load_world
      load_world(wm, self.cfg.f51_parent, self.cfg.f51_parent_step or None)
    elif self.cfg.f52_group:
      from supermimic.f52 import load_world
      load_world(wm, self.cfg.f52_parent, self.cfg.f52_parent_step or None)
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.wandb_run_path is not None:
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics, self._representation, self.cfg.wm, device=self.device
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

    # 真实仿真采集侧的回合级 IMU 静态偏置与因果延迟状态（仅 proprio 模式启用）
    proprio = self.cfg.actor_obs == "proprio"
    self._use_sim_imu_bias = proprio and (
      self.cfg.imu_gravity_bias_deg[0] > 0.0
      or self.cfg.imu_gravity_bias_deg[1] > 0.0
      or self.cfg.imu_gyro_bias_radps > 0.0
    )
    self._sim_imu_rot_bias: torch.Tensor | None = None
    self._sim_imu_gyro_bias: torch.Tensor | None = None
    self._sim_action_delay_prob = float(self.cfg.action_delay_prob) if proprio else 0.0
    self._sim_action_delay = torch.zeros(
      self.env.num_envs, dtype=torch.bool, device=self.device
    )
    self._sim_last_policy_action = torch.zeros(
      (self.env.num_envs, self._num_actions), dtype=torch.float32, device=self.device
    )

  def _reset_sim_perturbations(self, env_mask: torch.Tensor | None = None) -> None:
    """初始化或按 env_mask 重采样真实仿真采集侧的 IMU 静态偏置与动作延迟状态。"""
    num_envs = self.env.num_envs
    if self._use_sim_imu_bias:
      rot_new, gyro_new = self._representation.sample_imu_static_bias(
        num_envs,
        self.cfg.imu_gravity_bias_deg[0],
        self.cfg.imu_gravity_bias_deg[1],
        self.cfg.imu_gyro_bias_radps,
        device=self.device,
      )
      if env_mask is None or self._sim_imu_rot_bias is None or self._sim_imu_gyro_bias is None:
        self._sim_imu_rot_bias = rot_new
        self._sim_imu_gyro_bias = gyro_new
      else:
        m = env_mask.bool()
        self._sim_imu_rot_bias = torch.where(
          m[:, None, None], rot_new, self._sim_imu_rot_bias
        )
        self._sim_imu_gyro_bias = torch.where(
          m[:, None], gyro_new, self._sim_imu_gyro_bias
        )
    if self._sim_action_delay_prob > 0.0:
      delay_new = torch.rand(num_envs, device=self.device) < self._sim_action_delay_prob
      if env_mask is None:
        self._sim_action_delay = delay_new
        self._sim_last_policy_action.zero_()
      else:
        m = env_mask.bool()
        self._sim_action_delay = torch.where(m, delay_new, self._sim_action_delay)
        self._sim_last_policy_action = torch.where(
          m[:, None], torch.zeros_like(self._sim_last_policy_action), self._sim_last_policy_action
        )

  def _align_actor_last_action(self, raw_actor: torch.Tensor) -> torch.Tensor:
    """开启延迟时将 proprio 末尾的 last_action 对齐为策略自身上一拍发出的动作。"""
    if self._sim_action_delay_prob <= 0.0:
      return raw_actor
    return torch.cat(
      [raw_actor[..., : -self._num_actions], self._sim_last_policy_action], dim=-1
    )

  def _corrupt_sim_sensor(self, raw_actor: torch.Tensor) -> torch.Tensor:
    """对真实仿真 proprio 观测依次注入回合静态 IMU 偏置与逐帧均匀白噪声。"""
    obs = self._representation.apply_imu_static_bias(
      raw_actor, self._sim_imu_rot_bias, self._sim_imu_gyro_bias
    )
    return self._representation.add_proprio_noise(obs)

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    self._reset_sim_perturbations(env_mask=None)
    if self.cfg.history_length == 1:
      return
    raw_actor = self._align_actor_last_action(
      self.env.get_observations()["actor"].to(self.device)
    )
    seed = self._corrupt_sim_sensor(raw_actor)
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._corrupt_sim_sensor(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``sample_start``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Replay buffer fields."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    return schema

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict,
    extra_fields: dict[str, torch.Tensor],
    prev_action_override: torch.Tensor | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env, write the transition to the replay buffer and queue
    ``actor_td`` for the actor-normalizer update."""
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    raw_actions = actions.detach().clone()
    prev_action = (
      prev_action_override.detach().clone()
      if prev_action_override is not None
      else self.action_manager.action.clone()
    )

    next_obs, rewards, dones, extras = self.env.step(actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
      **extra_fields,
    }
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    self._pending_norm_updates.append(
      (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
    )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _create_log_dir(self) -> Path:
    """Create and return a timestamped log directory."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs", self.task_id, timestamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path) -> None:
    """Initialize the W&B run and link the registry artifacts."""
    wandb_config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }

    default_name = f"{self.task_id}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      config=wandb_config,
    )

    if self.registry_name:
      api = wandb.Api()
      for name in self.registry_name.split(","):
        name = name.strip()
        if ":" not in name:
          name = name + ":latest"
        print(f"[INFO] Linking registry artifact: {name}")
        artifact = api.artifact(name)
        wandb.run.use_artifact(artifact)

  def _cleanup(self) -> None:
    """Close environment and finish W&B run."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    wandb.finish()

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device)
    self.f45 = None
    if self.cfg.f45_group:
      from supermimic.f45 import Walk45, load_actor
      load_actor(actor, self.cfg.f45_parent)
      self.f45 = Walk45(self, actor)
    elif self.cfg.f65b_group:
      from supermimic.f65b import Jog65b, load_actor
      load_actor(actor, self.cfg.f65b_parent, self.cfg.f65b_parent_step or None)
      self.f45 = Jog65b(self, actor)
    elif self.cfg.f65_group:
      from supermimic.f65 import Jog65
      self.f45 = Jog65(self, actor)
    elif self.cfg.f64b_group:
      from supermimic.f64b import Jog64b
      self.f45 = Jog64b(self, actor)
    elif self.cfg.f64_group:
      from supermimic.f64 import Jog64
      self.f45 = Jog64(self, actor)
    elif self.cfg.f63b_group:
      from supermimic.f63b import Jog63b
      self.f45 = Jog63b(self, actor)
    elif self.cfg.f63_group:
      from supermimic.f63 import Jog63
      self.f45 = Jog63(self, actor)
    elif self.cfg.f62b_group:
      from supermimic.f62b import Jog62b
      self.f45 = Jog62b(self, actor)
    elif self.cfg.f62_group:
      from supermimic.f62 import Jog62
      self.f45 = Jog62(self, actor)
    elif self.cfg.f61b_group:
      from supermimic.f61b import Jog61b
      self.f45 = Jog61b(self, actor)
    elif self.cfg.f61_group:
      from supermimic.f61 import Jog61
      self.f45 = Jog61(self, actor)
    elif self.cfg.f60_parent:
      from supermimic.f60 import Jog60, load_actor
      load_actor(actor, self.cfg.f60_parent)
      self.f45 = Jog60(self, actor)
    elif self.cfg.f46_group:
      from supermimic.f46 import Walk46, load_actor
      load_actor(actor, self.cfg.f46_parent)
      self.f45 = Walk46(self, actor)
    elif self.cfg.f50_group:
      from supermimic.f50 import Run50, load_actor
      load_actor(actor, self.cfg.f50_parent, self.cfg.f50_parent_step or None)
      self.f45 = Run50(self, actor)
    elif self.cfg.f51_group:
      from supermimic.f51 import Run51, load_actor
      load_actor(actor, self.cfg.f51_parent, self.cfg.f51_parent_step or None)
      self.f45 = Run51(self, actor)
    elif self.cfg.f52_group:
      from supermimic.f52 import Run52, load_actor
      load_actor(actor, self.cfg.f52_parent, self.cfg.f52_parent_step or None)
      self.f45 = Run52(self, actor)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    critic_input_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    policy_cfg = self.cfg.policy

    self.wm_env = WorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      imu_gravity_bias_deg=self.cfg.imu_gravity_bias_deg,
      imu_gyro_bias_radps=self.cfg.imu_gyro_bias_radps,
      action_delay_prob=self.cfg.action_delay_prob,
      imagination_push_prob=self.cfg.imagination_push_prob,
      imagination_push_lin_vel=self.cfg.imagination_push_lin_vel,
      imagination_push_ang_vel=self.cfg.imagination_push_ang_vel,
    )
    self.wm_env.f45 = self.f45
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device
      )

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    if proprio and self.cfg.history_length == 1:
      sensor = self._corrupt_sim_sensor(sim_actor_obs)
    else:
      sensor = self._representation.compute_actor_sensor(
        rep_state,
        sim_ctx,
        aux_state=aux_state,
        sim_actor_obs=sim_actor_obs if proprio else None,
        noisy=proprio,
      )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = self._align_actor_last_action(obs["actor"].to(self.device))

      # Pre-step frames; env.step() advances time_steps in place.
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      actions = self.policy_learner.actor(actor_td)
      # 6.1 scratch: warmup 期间在动作上叠加随机探索，actor 权重仍保持冻结
      if (
        self.policy_learner.warming
        and self.f45 is not None
        and hasattr(self.f45, "explore")
      ):
        actions = self.f45.explore(actions)
      # 因果延迟：送入物理引擎与 ReplayBuffer['action'] 的是实际生效动作 exec_actions
      if self._sim_action_delay_prob > 0.0:
        prev_policy_action = self._sim_last_policy_action.clone()
        exec_actions = torch.where(
          self._sim_action_delay[:, None], prev_policy_action, actions
        )
      else:
        prev_policy_action = None
        exec_actions = actions

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        exec_actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
        prev_action_override=prev_policy_action,
      )
      if self._sim_action_delay_prob > 0.0:
        self._sim_last_policy_action = actions.detach().clone()
      # 对本步 reset 的环境重采样回合级静态 IMU 偏置与动作延迟，并清零其 last_policy_action
      self._reset_sim_perturbations(env_mask=dones)
      if self.f45 is not None:
        self.f45.reset(dones)
      next_actor = self._align_actor_last_action(next_obs["actor"].to(self.device))
      self._advance_sim_history(next_actor, dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      if self._sampler is not None:
        # A failure on a step that also times out counts as the time-out.
        manager = self.env.unwrapped.termination_manager
        truncated = manager.time_outs.to(self.device, torch.bool)
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          if self.f45 is not None:
            weights = self.f45.weights(weights)
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    if self.policy_learner.warming:
      return
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self._init_wandb(log_dir)
    if self.f45 is not None:
      self.policy_learner.set_warming(True)
      self.f45.curriculum(0)
      self.motion_cmd.set_sampling_distribution(
        self.f45.weights(torch.ones_like(self.f45.bin_labels, dtype=torch.float32)))
      torch.save(self.policy_learner.actor.state_dict(), log_dir / "actor_initial.pt")
      torch.save(self._wm.bundle(), log_dir / "world_model_initial.pt")
      torch.save(self.policy_learner.critic.state_dict(), log_dir / "critic_initial.pt")

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for step in range(self.cfg.max_iterations):
      if self.f45 is not None:
        self.f45.curriculum(step)
        warmup_steps = getattr(self.f45, "warmup_steps", 40 if self.f45.smoke else 1000)
        if step == warmup_steps:
          import gc
          from supermimic.f45 import check_frozen
          from supermimic.learners.learner_utils import reset_capture_pool
          check_frozen(self.policy_learner.actor, log_dir)
          # 同步释放 WM 与 Policy 旧图并切换至全新共享 CUDA Graph 显存池，避免跨图显存复用冲突
          self.world_model_learner._captured_update = None
          self.policy_learner._captured_update = None
          gc.collect()
          reset_capture_pool()
          self.world_model_learner.reset_capture()
          self.policy_learner.set_warming(False)
        if hasattr(self.f45, "maybe_update_lr") and not self.policy_learner.warming:
          self.f45.maybe_update_lr(step, self.policy_learner)
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        starts = (
          sample_start(
            self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
          )
          for _ in range(self.cfg.policy.num_batches)
        )

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update(starts)
        policy_learn_time += time.time() - start_policy_time

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if step % self.cfg.log_interval == 0:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      done = step + 1
      if self.f45 is not None and (done % 200 == 0 or done == 40):
        values = {k: float(v) for k, v in loss_dict.items() if k.startswith("Policy/")}
        if not all(math.isfinite(v) for v in values.values()):
          raise FloatingPointError(values)
        print("[4.5] progress", done, time.time(), values,
              "resets", self.f45.samples.tolist(), flush=True)
      save_step = done if self.f45 is not None else step
      if save_step % self.cfg.save_interval == 0 or (
        self.f45 is not None and done == self.cfg.max_iterations
      ):
        assert wandb.run is not None  # _init_wandb ran before the loop
        # The previous version must be logged before its files are overwritten.
        if upload is not None:
          upload.result()
        world_model_path = str(log_dir / "world_model.pt")
        actor_path = str(log_dir / "actor.pt")
        torch.save(self._wm.bundle(), world_model_path)
        torch.save(self.policy_learner.actor.state_dict(), actor_path)
        checkpoint_files = [world_model_path, actor_path]
        critic = getattr(self.policy_learner, "critic", None)
        if critic is not None:
          critic_path = str(log_dir / "critic.pt")
          torch.save(critic.state_dict(), critic_path)
          checkpoint_files.append(critic_path)
        # Versioned copies: the platform's file watcher reliably picks up *new* paths,
        # while in-place overwrites of the same filename were never uploaded in practice.
        for src in list(checkpoint_files):
          stem = Path(src).stem
          versioned = log_dir / f"{stem}_{save_step:07d}.pt"
          if not versioned.exists():
            shutil.copy2(src, versioned)
            checkpoint_files.append(str(versioned))
        # Skip ONNX export on huge datasets.
        if (
          self._representation.actor_obs_mode == "proprio"
          and self.motion.time_step_total <= 15_000
        ):
          checkpoint_files += export_actor_as_onnx(
            actor=self.policy_learner.actor,
            env=self.env.unwrapped,
            path=str(log_dir),
            run_name=wandb.run.name,
            term_widths=self._representation.proprio_term_widths(self._num_actions),
          )
        upload = uploader.submit(log_model_artifact, checkpoint_files)

    uploader.shutdown()
    self._cleanup()
