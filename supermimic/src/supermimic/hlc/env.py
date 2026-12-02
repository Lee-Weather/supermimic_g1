"""阶段 2b 自由速度 HLC 训练所用的 mjlab 环境配置与冻结底座包装器。

设计原则：
1. 物理底座与 `exp_sm_3` 100% 同源：直接基于 `gencoord_env_cfg` 构建 G1 29-DoF 实体、
   per-joint `G1_ACTION_SCALE`、步长 `dt = 0.02 s`（50 Hz）以及 `full_state` 观测。
2. 移除 `motion` 参考跟踪命令、motion 奖励与 `anchor_pos`/`anchor_ori`/`motion_end` 终止，
   改用自由速度命令采样、显式三轴速度 + 零速静立 + 流形/物理护栏奖励，以及自由倾倒/高度终止。
3. 首轮对比实验（`exp_sm_5a`）默认关闭 DR（`enable_dr=False`），与 `exp_sm_4` 保持平地无 DR
   公平对拍；后续（`exp_sm_5b`）可通过 `--enable-dr` 一键开启摩擦/质心/编码器偏置与外力推搡。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mjlab.envs.mdp as mdp
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from supermimic.hlc.networks import FrozenSuperMimicDecoder
from supermimic.tasks.env_cfgs import gencoord_env_cfg
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state


@dataclass
class HLCVelocityEnvCfg:
  """自由速度指令分布、控制频率与奖励权重配置。"""

  # 指令全量程（覆盖新版 90 条 walk_only 真实能力边界，不做 conservative 截断）
  vx_range: tuple[float, float] = (-0.7, 1.1)
  vy_range: tuple[float, float] = (-0.5, 0.5)
  wz_range: tuple[float, float] = (-2.0, 2.0)

  # 指令重采样策略
  resample_time_range_s: tuple[float, float] = (3.0, 5.0)
  stand_prob: float = 0.20          # 20% 零速停稳样本
  single_axis_prob: float = 0.45    # 45% 单轴纯运动（直行/后退/纯侧移/纯原地转），利于轴间解耦
  # 其余 35% 为随机三轴组合运动

  # HLC 每次决策驱动冻结 decoder 步进的物理步数（1 = 50 Hz，5 = 10 Hz）
  llc_steps: int = 1
  episode_length_s: float = 20.0
  enable_dr: bool = False

  # 显式速度跟踪奖励权重与尺度
  w_track_vx: float = 1.5
  w_track_vy: float = 1.2
  w_track_wz: float = 1.2
  k_vx: float = 4.0                 # exp(-k_vx * (vx - vx_cmd)^2)
  k_vy: float = 6.0
  k_wz: float = 1.5

  # 零速静立惩罚（复用 G1_ase_h 验证过的脚部线速度 + 腿部关节速度项）
  w_stand_foot_vel: float = 1.0
  w_stand_leg_vel: float = 0.2
  w_stand_base_vel: float = 1.5

  # 步态流形与物理平滑护栏
  w_latent_smooth: float = 0.25     # 50 Hz 下相邻帧 z 变化率惩罚
  w_latent_prior: float = 0.02      # 轻量马氏/标准化先验拉回，防止自由过渡态冲出流形
  w_tilt: float = 1.0               # 躯干倾角惩罚 (g_b_x^2 + g_b_y^2)
  w_action_rate: float = 0.05       # 29 维关节输出变化率惩罚
  w_alive: float = 0.2              # 存活基础奖励
  fall_penalty: float = 5.0         # 非超时跌倒终止一次性惩罚


def make_hlc_velocity_env_cfg(
  num_envs: int,
  *,
  episode_length_s: float = 20.0,
  enable_dr: bool = False,
) -> ManagerBasedRlEnvCfg:
  """构建与 `exp_sm_3` 物理参数 100% 同源的自由速度 mjlab 环境配置。"""
  cfg = gencoord_env_cfg(play=False)
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = episode_length_s

  # 仅保留 full_state 观测，彻底移除对 motion 命令的依赖
  cfg.observations = {"full_state": cfg.observations["full_state"]}
  cfg.commands = {}
  cfg.rewards = {}
  cfg.curriculum = {}
  cfg.metrics = {}

  # 自由重置事件：机身在平地小范围随机位置与全向朝向初始化，关节在默认站姿附近微扰
  events: dict[str, EventTermCfg] = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.0, 0.02),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (-0.05, 0.05),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }

  if enable_dr:
    # 复用 gencoord_env_cfg 原本配置好的摩擦/质心/编码器偏置随机化，并补充外力推搡
    for key in ("foot_friction", "base_com", "encoder_bias"):
      if key in cfg.events:
        events[key] = cfg.events[key]
    events["push_robot"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(2.0, 5.0),
      params={
        "velocity_range": {
          "x": (-0.35, 0.35),
          "y": (-0.35, 0.35),
          "z": (-0.1, 0.1),
          "roll": (-0.25, 0.25),
          "pitch": (-0.25, 0.25),
          "yaw": (-0.4, 0.4),
        },
      },
    )
  cfg.events = events

  # 自由速度终止条件：超时 / 躯干倾角超 65° / 根部高度低于 0.38 m / 数值 NaN
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": math.radians(65.0)},
    ),
    "low_root": TerminationTermCfg(
      func=mdp.root_height_below_minimum,
      params={"minimum_height": 0.38},
    ),
    "nan": TerminationTermCfg(func=mdp.nan_detection),
  }

  return cfg


class FrozenDecoderVelocityEnv:
  """将 mjlab G1 环境与冻结 `exp_sm_3` Decoder 封装为 HLC 的向量化 RL 环境。

  - 动作输入：HLC 的 pre-tanh 输出 `u_raw` [N, 32]（内部经 `z = tanh(u_raw)` 送入冻结底座）；
  - 状态输出：`(cmd [N, 3], rep_state [N, 68])`；
  - 奖励输出：显式三轴速度跟踪 + 零速静立 + Latent 平滑/先验 + 姿态/动作平滑。
  """

  def __init__(
    self,
    env: ManagerBasedRlEnv,
    frozen_decoder: FrozenSuperMimicDecoder,
    cfg: HLCVelocityEnvCfg,
    *,
    latent_mean: torch.Tensor | None = None,
    latent_std: torch.Tensor | None = None,
  ) -> None:
    self.env = env
    self.decoder = frozen_decoder.freeze()
    self.cfg = cfg
    self.num_envs = env.num_envs
    self.device = torch.device(env.device)
    self.step_dt = float(env.step_dt)
    self.hlc_dt = self.step_dt * cfg.llc_steps

    # 定位双脚刚体与 12 个下肢关节，用于计算零速静立惩罚
    self.robot = env.scene["robot"]
    body_names = list(self.robot.body_names)
    self._foot_body_ids = torch.tensor(
      [body_names.index("left_ankle_roll_link"), body_names.index("right_ankle_roll_link")],
      dtype=torch.long,
      device=self.device,
    )
    joint_names = list(self.robot.joint_names)
    self._leg_joint_ids = torch.tensor(
      [i for i, n in enumerate(joint_names) if any(k in n for k in ("hip", "knee", "ankle"))],
      dtype=torch.long,
      device=self.device,
    )

    # 阶段 0 离线统计的流形中心与尺度（用于轻量先验惩罚）
    if latent_mean is not None and latent_std is not None:
      self._z_mean = latent_mean.reshape(1, -1).to(self.device, dtype=torch.float32)
      self._z_std = latent_std.reshape(1, -1).to(self.device, dtype=torch.float32).clamp(min=0.05)
    else:
      self._z_mean = torch.zeros(1, frozen_decoder.latent_dim, device=self.device)
      self._z_std = torch.ones(1, frozen_decoder.latent_dim, device=self.device)

    # 运行期状态缓存
    self.cmd = torch.zeros(self.num_envs, 3, device=self.device)
    self._cmd_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._prev_z = self._z_mean.expand(self.num_envs, -1).clone()
    self._prev_action = torch.zeros(self.num_envs, frozen_decoder.action_dim, device=self.device)
    self.rep_state = torch.zeros(self.num_envs, frozen_decoder.obs_dim, device=self.device)

    self._resample_lo = max(1, int(round(cfg.resample_time_range_s[0] / self.hlc_dt)))
    self._resample_hi = max(self._resample_lo, int(round(cfg.resample_time_range_s[1] / self.hlc_dt)))

  def _extract_rep_state(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    return compute_gencoord_state(obs_dict["full_state"].to(self.device))

  def _sample_commands(self, env_ids: torch.Tensor) -> None:
    """按站立 / 单轴 / 三轴组合混合采样速度指令，并刷新重采样倒计时。"""
    n = int(env_ids.numel())
    if n == 0:
      return
    cfg = self.cfg
    dev = self.device

    vx = torch.empty(n, device=dev).uniform_(*cfg.vx_range)
    vy = torch.empty(n, device=dev).uniform_(*cfg.vy_range)
    wz = torch.empty(n, device=dev).uniform_(*cfg.wz_range)
    cmd = torch.stack([vx, vy, wz], dim=-1)

    u = torch.rand(n, device=dev)
    # 1) 零速停稳样本
    is_stand = u < cfg.stand_prob
    cmd[is_stand] = 0.0

    # 2) 单轴纯运动样本（随机保留 vx / vy / wz 中的一个轴，强化轴间解耦）
    is_single = (~is_stand) & (u < cfg.stand_prob + cfg.single_axis_prob)
    if bool(is_single.any()):
      single_idx = torch.nonzero(is_single, as_tuple=False).squeeze(-1)
      # 权重分布：40% 前进/后退，30% 纯侧移，30% 纯原地转
      axis_u = torch.rand(single_idx.numel(), device=dev)
      keep_axis = torch.where(
        axis_u < 0.4,
        torch.zeros_like(single_idx),
        torch.where(axis_u < 0.7, torch.ones_like(single_idx), torch.full_like(single_idx, 2)),
      )
      mask = torch.zeros((single_idx.numel(), 3), dtype=torch.bool, device=dev)
      mask[torch.arange(single_idx.numel(), device=dev), keep_axis] = True
      cmd[single_idx] = torch.where(mask, cmd[single_idx], torch.zeros_like(cmd[single_idx]))

    # 极小非零指令直接归零，避免模糊死区
    near_zero = (cmd[:, 0].abs() < 0.05) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.1)
    cmd[near_zero] = 0.0

    self.cmd[env_ids] = cmd
    self._cmd_timer[env_ids] = torch.randint(
      self._resample_lo, self._resample_hi + 1, (n,), device=dev
    )

  def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
    """重置全部环境并返回初始 `(cmd, rep_state)`。"""
    obs_dict, _ = self.env.reset()
    self.rep_state = self._extract_rep_state(obs_dict)
    all_ids = torch.arange(self.num_envs, device=self.device)
    self._sample_commands(all_ids)
    self._prev_z.copy_(self._z_mean.expand(self.num_envs, -1))
    self._prev_action.zero_()
    return self.cmd.clone(), self.rep_state.clone()

  @torch.no_grad()
  def step(
    self, u_raw: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """执行一次 HLC 决策（内部步进 `llc_steps` 步冻结 decoder 物理仿真）。

    返回：`(next_cmd, next_rep_state, reward, terminated, time_out, metrics)`
    """
    z = torch.tanh(u_raw)
    cfg = self.cfg

    total_reward = torch.zeros(self.num_envs, device=self.device)
    any_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    any_timeout = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    # 累加子步诊断指标
    vx_err_sum = torch.zeros(self.num_envs, device=self.device)
    vy_err_sum = torch.zeros(self.num_envs, device=self.device)
    wz_err_sum = torch.zeros(self.num_envs, device=self.device)
    tilt_sum = torch.zeros(self.num_envs, device=self.device)
    stand_speed_sum = torch.zeros(self.num_envs, device=self.device)
    stand_mask_sum = torch.zeros(self.num_envs, device=self.device)

    # 本次 HLC 步的 Latent 平滑与先验惩罚
    z_delta_sq = (z - self._prev_z).square().mean(dim=-1)
    z_prior_sq = ((z - self._z_mean) / self._z_std).square().mean(dim=-1)

    for _ in range(cfg.llc_steps):
      actions = self.decoder(z, self.rep_state)
      action_delta_sq = (actions - self._prev_action).square().mean(dim=-1)
      self._prev_action = actions

      obs_dict, _, terminated, truncated, _ = self.env.step(actions)
      self.rep_state = self._extract_rep_state(obs_dict)

      term_b = terminated.bool()
      trunc_b = truncated.bool()
      done_b = term_b | trunc_b
      any_terminated |= term_b
      any_timeout |= trunc_b

      # 分解当前体坐标系状态计算显式奖励
      _, g_b, v_b, w_b, _, vj = decompose_rep_state(self.rep_state)
      vx_err = (v_b[:, 0] - self.cmd[:, 0]).abs()
      vy_err = (v_b[:, 1] - self.cmd[:, 1]).abs()
      wz_err = (w_b[:, 2] - self.cmd[:, 2]).abs()

      r_vx = cfg.w_track_vx * torch.exp(-cfg.k_vx * vx_err.square())
      r_vy = cfg.w_track_vy * torch.exp(-cfg.k_vy * vy_err.square())
      r_wz = cfg.w_track_wz * torch.exp(-cfg.k_wz * wz_err.square())

      # 零速静立专项惩罚（仅在指令全零时生效）
      is_stand = (
        (self.cmd[:, 0].abs() < 1e-4)
        & (self.cmd[:, 1].abs() < 1e-4)
        & (self.cmd[:, 2].abs() < 1e-4)
      ).float()
      foot_vel_sq = self.robot.data.body_link_lin_vel_w[:, self._foot_body_ids, :].square().sum(dim=-1).mean(dim=-1)
      leg_vel_sq = vj[:, self._leg_joint_ids].square().mean(dim=-1)
      base_speed_sq = v_b[:, :2].square().sum(dim=-1) + 0.25 * w_b[:, 2].square()
      p_stand = is_stand * (
        cfg.w_stand_foot_vel * foot_vel_sq
        + cfg.w_stand_leg_vel * leg_vel_sq
        + cfg.w_stand_base_vel * base_speed_sq
      )

      # 躯干倾角与动作变化率惩罚
      tilt_sq = g_b[:, 0].square() + g_b[:, 1].square()
      p_tilt = cfg.w_tilt * tilt_sq
      p_act = cfg.w_action_rate * action_delta_sq

      step_rew = r_vx + r_vy + r_wz + cfg.w_alive - p_stand - p_tilt - p_act
      step_rew = step_rew - cfg.fall_penalty * term_b.float()
      total_reward += step_rew

      # 统计诊断量
      vx_err_sum += vx_err
      vy_err_sum += vy_err
      wz_err_sum += wz_err
      tilt_sum += torch.acos(torch.clamp(-g_b[:, 2], -1.0, 1.0))
      stand_speed_sum += is_stand * v_b[:, :2].norm(dim=-1)
      stand_mask_sum += is_stand

      # 遇到复位环境时立即清空其 prev_action，避免跨回合动作差爆炸
      if bool(done_b.any()):
        self._prev_action[done_b] = 0.0

    # 聚合子步并加上 HLC 级 Latent 护栏项
    reward = total_reward / cfg.llc_steps - cfg.w_latent_smooth * z_delta_sq - cfg.w_latent_prior * z_prior_sq

    # 更新 prev_z 与指令重采样计时器
    self._prev_z = z.clone()
    done_any = any_terminated | any_timeout
    self._cmd_timer -= 1
    need_resample = done_any | (self._cmd_timer <= 0)
    if bool(done_any.any()):
      self._prev_z[done_any] = self._z_mean.expand(int(done_any.sum().item()), -1)
    if bool(need_resample.any()):
      self._sample_commands(torch.nonzero(need_resample, as_tuple=False).squeeze(-1))

    stand_denom = stand_mask_sum.sum().clamp(min=1.0)
    metrics = {
      "vx_mae": float((vx_err_sum / cfg.llc_steps).mean().item()),
      "vy_mae": float((vy_err_sum / cfg.llc_steps).mean().item()),
      "wz_mae": float((wz_err_sum / cfg.llc_steps).mean().item()),
      "stand_speed": float((stand_speed_sum.sum() / stand_denom).item()),
      "z_delta": float(z_delta_sq.sqrt().mean().item()),
      "z_prior_rms": float(z_prior_sq.sqrt().mean().item()),
      "tilt_deg": float(math.degrees((tilt_sum / cfg.llc_steps).mean().item())),
      "fall_rate": float(any_terminated.float().mean().item()),
    }
    return self.cmd.clone(), self.rep_state.clone(), reward, any_terminated, any_timeout, metrics
