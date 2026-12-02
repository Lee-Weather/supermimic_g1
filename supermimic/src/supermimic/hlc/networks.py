"""HLC 网络定义、SuperMimic 冻结底座加载器与检查点持久化工具。

架构约定（与现有 `obs[1, 71] -> actions[1, 29]` 部署契约严格对齐）：
- 输入：`cmd` [B, 3]（体坐标系目标 `[vx, vy, wz]`）+ `rep_state` [B, 68]（广义坐标本体状态）
- 归一化：`rep_state` 复用冻结底座的 `obs_normalizer`；`cmd` 使用独立均值/标准差缓冲
- HLC 主干：`build_mlp(71, hidden_dims, 32)`（与 `supermimic.models.build_mlp` 完全一致：
  `Linear -> LayerNorm -> GELU`，便于无 torch 的纯 NumPy/ONNX 合并导出）
- 阶段 2a（纯监督）与推理期：`z = tanh(mu)`
- 阶段 2b（PPO 探索期）：在 pre-tanh 空间采样 `u ~ N(mu, diag(std^2))`，送入冻结
  `decoder` 前经 `z = tanh(u)` 映射到 `(-1, 1)^32`
"""

from __future__ import annotations

import hashlib
import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from supermimic.models import _CudaGraphNormalization, build_mlp

NORMALIZER_EPS = 1e-2  # 与 rsl_rl.modules.EmpiricalNormalization 默认 eps=1e-2 对齐
REP_STATE_DIM = 68
CMD_DIM = 3
LATENT_DIM = 32
ACTION_DIM = 29


def sha256_file(path: str | Path) -> str:
  """计算文件 SHA256 十六进制摘要，用于校验 HLC 与冻结底座的绑定关系。"""
  h = hashlib.sha256()
  with Path(path).open("rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def _infer_mlp_dims(state_dict: dict[str, torch.Tensor], prefix: str) -> tuple[int, tuple[int, ...], int]:
  """从 `build_mlp` 产出的 state_dict 自动推断 (in_dim, hidden_dims, out_dim)。"""
  linear_ids = sorted(
    int(k[len(prefix) + 1 : -len(".weight")])
    for k, v in state_dict.items()
    if k.startswith(prefix + ".") and k.endswith(".weight") and v.ndim == 2
  )
  if not linear_ids:
    raise KeyError(f"在 state_dict 中找不到前缀为 {prefix!r} 的线性层权重")
  shapes = [tuple(state_dict[f"{prefix}.{i}.weight"].shape) for i in linear_ids]
  in_dim = shapes[0][1]
  out_dim = shapes[-1][0]
  hidden_dims = tuple(s[0] for s in shapes[:-1])
  return in_dim, hidden_dims, out_dim


def _strip_subdict(state_dict: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
  """按前缀提取子模块 state_dict。"""
  head = prefix + "."
  return {k[len(head) :]: v for k, v in state_dict.items() if k.startswith(head)}


class FrozenSuperMimicDecoder(nn.Module):
  """从 SuperMimic `actor.pt` 加载并冻结的 `obs_normalizer + decoder` 底座。

  注意：本模块所有参数均为 `requires_grad=False` 且固定为 `eval()` 模式，
  但前向计算保留对输入 `z` 的自动求导，因此支持阶段 2a 的动作空间加权蒸馏损失。
  """

  def __init__(
    self,
    obs_dim: int,
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    action_dim: int,
  ) -> None:
    super().__init__()
    self.obs_dim = obs_dim
    self.latent_dim = latent_dim
    self.hidden_dims = hidden_dims
    self.action_dim = action_dim

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.decoder = build_mlp(latent_dim + obs_dim, hidden_dims, output_dim=action_dim)

  @classmethod
  def from_actor_checkpoint(
    cls, actor_path: str | Path, device: str | torch.device = "cpu"
  ) -> "FrozenSuperMimicDecoder":
    """从 `actor.pt` 加载底座权重并彻底冻结。"""
    path = Path(actor_path)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    dec_in_dim, hidden_dims, action_dim = _infer_mlp_dims(sd, "decoder")
    obs_dim = int(sd["obs_normalizer._mean"].numel())
    latent_dim = dec_in_dim - obs_dim
    if latent_dim <= 0:
      raise ValueError(f"非法解码器维度: dec_in={dec_in_dim}, obs_dim={obs_dim}")

    module = cls(obs_dim, latent_dim, hidden_dims, action_dim)
    module.obs_normalizer.load_state_dict(_strip_subdict(sd, "obs_normalizer"))
    module.decoder.load_state_dict(_strip_subdict(sd, "decoder"))
    module.to(device)
    module.freeze()
    return module

  def freeze(self) -> "FrozenSuperMimicDecoder":
    """锁死所有参数与归一化统计量。"""
    self.eval()
    for p in self.parameters():
      p.requires_grad_(False)
    return self

  def train(self, mode: bool = True) -> "FrozenSuperMimicDecoder":
    # 防止外部误调用 `.train()` 导致归一化器或层状态切换
    del mode
    return super().train(False)

  def normalize_obs(self, rep_state: torch.Tensor) -> torch.Tensor:
    """使用冻结底座的 `obs_normalizer` 对 68 维 `rep_state` 做标准化。"""
    mean = self.obs_normalizer._mean.to(dtype=rep_state.dtype)
    std = self.obs_normalizer._std.to(dtype=rep_state.dtype)
    return (rep_state - mean) / (std + NORMALIZER_EPS)

  def decode_from_norm_obs(self, z: torch.Tensor, obs_norm: torch.Tensor) -> torch.Tensor:
    """输入 32 维 `z`（已过 tanh）与归一化后的 68 维 `obs_norm`，输出 29 维原始动作。"""
    return self.decoder(torch.cat([z, obs_norm], dim=-1))

  def forward(self, z: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
    """输入 32 维 `z`（已过 tanh）与原始 68 维 `rep_state`，输出 29 维原始动作。"""
    obs_norm = self.normalize_obs(rep_state)
    return self.decode_from_norm_obs(z, obs_norm)


class FrozenMotionTeacher(nn.Module):
  """从 `actor.pt` 加载并冻结的特权动作教师 `encoders.motion`（仅用于阶段 0 采集）。"""

  def __init__(
    self,
    goal_dim: int,
    hidden_dims: tuple[int, ...],
    latent_dim: int,
  ) -> None:
    super().__init__()
    self.goal_dim = goal_dim
    self.hidden_dims = hidden_dims
    self.latent_dim = latent_dim
    self.goal_normalizer = _CudaGraphNormalization(goal_dim)
    self.encoder = build_mlp(goal_dim, hidden_dims, output_dim=latent_dim)

  @classmethod
  def from_actor_checkpoint(
    cls, actor_path: str | Path, device: str | torch.device = "cpu"
  ) -> "FrozenMotionTeacher":
    path = Path(actor_path)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    goal_dim, hidden_dims, latent_dim = _infer_mlp_dims(sd, "encoders.motion")
    module = cls(goal_dim, hidden_dims, latent_dim)
    module.goal_normalizer.load_state_dict(_strip_subdict(sd, "goal_normalizers.motion"))
    module.encoder.load_state_dict(_strip_subdict(sd, "encoders.motion"))
    module.to(device)
    module.eval()
    for p in module.parameters():
      p.requires_grad_(False)
    return module

  @torch.no_grad()
  def encode(self, goal_motion: torch.Tensor) -> torch.Tensor:
    """输入 640 维未来 10 帧参考动作目标，输出 32 维 `tanh` 隐变量 `z_motion`。"""
    mean = self.goal_normalizer._mean.to(dtype=goal_motion.dtype)
    std = self.goal_normalizer._std.to(dtype=goal_motion.dtype)
    goal_n = (goal_motion - mean) / (std + NORMALIZER_EPS)
    return torch.tanh(self.encoder(goal_n))


def extract_rep_state_stats(actor_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
  """从 `actor.pt` 读取冻结的 `obs_normalizer` 均值与标准差（形状均为 [1, 68]）。"""
  sd = torch.load(Path(actor_path), map_location="cpu", weights_only=False)
  return sd["obs_normalizer._mean"].float().clone(), sd["obs_normalizer._std"].float().clone()


class StatefulHLCActor(nn.Module):
  """50 Hz 状态感知高层策略网络 `HLC(cmd[3], rep_state[68]) -> z[32]`。

  - 阶段 2a（纯监督）：仅使用确定性均值头 `mean_latent(cmd, rep_state)`；
  - 阶段 2b（PPO 闭环）：在 pre-tanh 空间按 `N(mu, diag(std^2))` 采样 `u`，
    送入冻结底座前经 `z = tanh(u)` 映射到合法潜空间 `(-1, 1)^32`。
  """

  def __init__(
    self,
    cmd_dim: int = CMD_DIM,
    obs_dim: int = REP_STATE_DIM,
    latent_dim: int = LATENT_DIM,
    hidden_dims: tuple[int, ...] = (512, 256, 128),
    init_std: float = 0.2,
    min_std: float = 0.02,
    max_std: float = 1.0,
  ) -> None:
    super().__init__()
    self.cmd_dim = cmd_dim
    self.obs_dim = obs_dim
    self.latent_dim = latent_dim
    self.hidden_dims = tuple(hidden_dims)
    self.min_log_std = math.log(min_std)
    self.max_log_std = math.log(max_std)

    # 速度指令标准化参数（由阶段 0 参考统计量写入，导出 ONNX 时一并折入计算图）
    self.register_buffer("cmd_mean", torch.zeros(cmd_dim, dtype=torch.float32))
    self.register_buffer("cmd_std", torch.ones(cmd_dim, dtype=torch.float32))
    # 复用冻结底座的 obs_normalizer 统计量副本，使 HLC 自身即可独立完成归一化与导出
    self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
    self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))

    # 主干采用与 SuperMimic 相同的 build_mlp（Linear -> LayerNorm -> GELU -> ... -> Linear）
    self.mlp = build_mlp(cmd_dim + obs_dim, self.hidden_dims, output_dim=latent_dim)

    # PPO 阶段使用的 32 维可学习探索对数标准差
    self.log_std = nn.Parameter(torch.full((latent_dim,), math.log(init_std), dtype=torch.float32))

  def set_cmd_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
    """设置速度指令归一化统计量（自动保护防除零）。"""
    self.cmd_mean.copy_(mean.reshape(-1).to(self.cmd_mean.device, dtype=torch.float32))
    self.cmd_std.copy_(
      std.reshape(-1).clamp(min=1e-2).to(self.cmd_std.device, dtype=torch.float32)
    )

  def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
    """同步冻结底座的 `obs_normalizer` 统计量。"""
    self.obs_mean.copy_(mean.reshape(-1).to(self.obs_mean.device, dtype=torch.float32))
    self.obs_std.copy_(std.reshape(-1).to(self.obs_std.device, dtype=torch.float32))

  def reset_std(self, init_std: float) -> None:
    """重置探索标准差（例如由阶段 2a 进入阶段 2b 时设置初始探索幅度）。"""
    val = max(self.min_log_std, min(self.max_log_std, math.log(init_std)))
    with torch.no_grad():
      self.log_std.fill_(val)

  def init_output_bias_from_latent(self, z_center: torch.Tensor) -> None:
    """将输出层偏置初始化为给定隐空间中心 `atanh(z_center)`，避免冷启动落入极端区。"""
    last_linear = self.mlp[-1]
    assert isinstance(last_linear, nn.Linear)
    with torch.no_grad():
      safe = z_center.reshape(-1).clamp(-0.95, 0.95).to(last_linear.bias.device, dtype=torch.float32)
      last_linear.weight.mul_(0.05)
      last_linear.bias.copy_(torch.atanh(safe))

  def normalize_inputs(
    self, cmd: torch.Tensor, rep_state: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """对 `[cmd, rep_state]` 执行与部署端完全一致的标准化。"""
    cmd_n = (cmd - self.cmd_mean) / (self.cmd_std + NORMALIZER_EPS)
    obs_n = (rep_state - self.obs_mean) / (self.obs_std + NORMALIZER_EPS)
    return cmd_n, obs_n

  def mean_raw(self, cmd: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
    """确定性 pre-tanh 输出 `mu` [B, 32]。"""
    cmd_n, obs_n = self.normalize_inputs(cmd, rep_state)
    return self.mlp(torch.cat([cmd_n, obs_n], dim=-1))

  def mean_latent(self, cmd: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
    """确定性隐变量输出 `z = tanh(mu)` [B, 32]（阶段 2a、BC 锚定与推理期使用）。"""
    return torch.tanh(self.mean_raw(cmd, rep_state))

  def current_std(self) -> torch.Tensor:
    """当前被安全截断后的探索标准差 [32]。"""
    return torch.exp(self.log_std.clamp(self.min_log_std, self.max_log_std))

  def sample(
    self, cmd: torch.Tensor, rep_state: torch.Tensor, deterministic: bool = False
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PPO 采集步：返回 `(u_raw, z_latent, log_prob)`。"""
    mu = self.mean_raw(cmd, rep_state)
    std = self.current_std()
    if deterministic:
      u = mu
    else:
      u = mu + std * torch.randn_like(mu)
    log_prob = _diag_gaussian_log_prob(u, mu, std)
    return u, torch.tanh(u), log_prob

  def evaluate(
    self, cmd: torch.Tensor, rep_state: torch.Tensor, u_raw: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PPO 更新步：给定旧动作 `u_raw`，返回 `(log_prob, entropy, mu, std)`。"""
    mu = self.mean_raw(cmd, rep_state)
    std = self.current_std().expand_as(mu)
    log_prob = _diag_gaussian_log_prob(u_raw, mu, std)
    entropy = _diag_gaussian_entropy(std)
    return log_prob, entropy, mu, std


def _diag_gaussian_log_prob(
  u: torch.Tensor, mu: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
  """32 维独立对角高斯分布对数概率 [B]。"""
  var = std * std
  return -0.5 * (((u - mu) ** 2) / var + 2.0 * torch.log(std) + math.log(2.0 * math.pi)).sum(
    dim=-1
  )


def _diag_gaussian_entropy(std: torch.Tensor) -> torch.Tensor:
  """32 维独立对角高斯分布解析熵 [B]。"""
  return (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std)).sum(dim=-1)


class HLCCritic(nn.Module):
  """阶段 2b PPO 使用的独立价值网络 `V(cmd_norm, obs_norm, [priv]) -> [B]`。"""

  def __init__(
    self,
    input_dim: int = CMD_DIM + REP_STATE_DIM,
    hidden_dims: tuple[int, ...] = (512, 256, 128),
  ) -> None:
    super().__init__()
    self.input_dim = input_dim
    self.hidden_dims = tuple(hidden_dims)
    self.mlp = build_mlp(input_dim, self.hidden_dims, output_dim=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.mlp(x).squeeze(-1)


def save_hlc_checkpoint(
  path: str | Path,
  actor: StatefulHLCActor,
  *,
  stage: str,
  base_actor_path: str | Path,
  base_actor_sha256: str,
  critic: HLCCritic | None = None,
  metrics: dict[str, Any] | None = None,
  extra: dict[str, Any] | None = None,
  version_step: int | None = None,
) -> Path:
  """保存 HLC 检查点；若提供 `version_step` 则同时写一份版本化副本以适配云端上传 watcher。"""
  dst = Path(path)
  dst.parent.mkdir(parents=True, exist_ok=True)
  payload: dict[str, Any] = {
    "format": "supermimic_hlc_v1",
    "stage": stage,
    "actor_cfg": {
      "cmd_dim": actor.cmd_dim,
      "obs_dim": actor.obs_dim,
      "latent_dim": actor.latent_dim,
      "hidden_dims": list(actor.hidden_dims),
    },
    "actor_state_dict": actor.state_dict(),
    "base_actor_path": str(base_actor_path),
    "base_actor_sha256": base_actor_sha256,
    "metrics": metrics or {},
  }
  if critic is not None:
    payload["critic_cfg"] = {
      "input_dim": critic.input_dim,
      "hidden_dims": list(critic.hidden_dims),
    }
    payload["critic_state_dict"] = critic.state_dict()
  if extra:
    payload["extra"] = extra

  torch.save(payload, dst)
  if version_step is not None:
    versioned = dst.parent / f"{dst.stem}_{version_step:07d}{dst.suffix}"
    if not versioned.exists():
      shutil.copy2(dst, versioned)
  return dst


def load_hlc_checkpoint(
  path: str | Path,
  device: str | torch.device = "cpu",
  *,
  expected_base_sha256: str | None = None,
) -> tuple[StatefulHLCActor, dict[str, Any]]:
  """加载 HLC 检查点并可选校验其绑定的冻结底座 SHA256。"""
  ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
  if ckpt.get("format") != "supermimic_hlc_v1":
    raise ValueError(f"不支持的 HLC 检查点格式: {ckpt.get('format')!r}")
  if expected_base_sha256 is not None:
    got = ckpt.get("base_actor_sha256", "")
    if got and got.lower() != expected_base_sha256.lower():
      raise ValueError(
        f"HLC 绑定的底座哈希不匹配: ckpt={got[:12]} vs 当前底座={expected_base_sha256[:12]}"
      )

  cfg = ckpt["actor_cfg"]
  actor = StatefulHLCActor(
    cmd_dim=int(cfg["cmd_dim"]),
    obs_dim=int(cfg["obs_dim"]),
    latent_dim=int(cfg["latent_dim"]),
    hidden_dims=tuple(cfg["hidden_dims"]),
  )
  actor.load_state_dict(ckpt["actor_state_dict"])
  actor.to(device)
  return actor, ckpt
