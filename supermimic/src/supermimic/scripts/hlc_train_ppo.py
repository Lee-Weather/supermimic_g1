"""阶段 2b：基于冻结 `exp_sm_3` 底座的 `mjlab` 真实物理 PPO + 双路 Latent BC 风格锚定训练。

总损失函数：
    L_2b = L_clip + c_v * L_V + c_ent * L_ent + lambda_bc(t) * L_bc

其中：
- 第 1 路（在线自由物理 PPO）：在 mjlab 4096 envs 真实物理中采样全向速度/静立轨迹，
  通过显式三轴速度跟踪、零速静立惩罚、Latent 平滑/先验与倾角/动作平滑优化 Actor (mu, std) 与 Critic；
- 第 2 路（离线参考库 Latent BC 风格锚定）：从阶段 0 配对参考库抽样，在确定性均值头
  `tanh(mu_HLC(cmd_ref, rep_ref))` 上计算 32 维 MSE，将步态风格持续锚定在 `exp_sm_3` 流形内；
- 冻结底座 `exp_sm_3` 的 `obs_normalizer + decoder` 全程保持 `eval()` 与零梯度。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.hlc.env import (
  FrozenDecoderVelocityEnv,
  HLCVelocityEnvCfg,
  make_hlc_velocity_env_cfg,
)
from supermimic.hlc.networks import (
  FrozenSuperMimicDecoder,
  HLCCritic,
  StatefulHLCActor,
  extract_rep_state_stats,
  load_hlc_checkpoint,
  save_hlc_checkpoint,
  sha256_file,
)
from supermimic.scripts.hlc_pretrain_bc import (
  classify_velocity_buckets,
  compute_balanced_sample_probs,
)


def compute_gae(
  rewards: torch.Tensor,
  values: torch.Tensor,
  last_value: torch.Tensor,
  terminated: torch.Tensor,
  time_outs: torch.Tensor,
  gamma: float,
  lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """时间维在前的广义优势估计（GAE），正确处理 `time_out` 价值自举。

  输入张量形状均为 `[T, N]`，`last_value` 形状为 `[N]`。
  """
  T = rewards.shape[0]
  advantages = torch.zeros_like(rewards)
  last_gae = torch.zeros_like(last_value)
  next_value = last_value

  for t in reversed(range(T)):
    # 真正跌倒时切断后续价值；时间上限截断（time_out）保留 bootstrap 价值
    not_term = 1.0 - terminated[t]
    not_done = 1.0 - torch.clamp(terminated[t] + time_outs[t], max=1.0)
    bootstrapped_r = rewards[t] + gamma * next_value * time_outs[t]
    delta = bootstrapped_r + gamma * next_value * not_done - values[t]
    # 若仅 terminated 为 1，则 not_done=0 且 time_outs=0 -> delta = r - V，不自举
    delta = torch.where(terminated[t] > 0.5, rewards[t] - values[t], delta)
    last_gae = delta + gamma * lam * not_done * last_gae * not_term
    advantages[t] = last_gae
    next_value = values[t]

  returns = advantages + values
  return advantages, returns


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
  sq = 0.0
  for p in params:
    if p.grad is not None:
      sq += float(p.grad.detach().square().sum().item())
  return float(sq**0.5)


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--model-dir", default="models/g1_walk90_motion_30k_20261201")
  ap.add_argument("--ref-path", default="logs/hlc_ref/hlc_ref_exp_sm_3.pt",
                  help="阶段 0 离线配对参考库（用于流形先验与双路 Latent BC 锚定）")
  ap.add_argument("--init-hlc", default="logs/hlc_pretrain_bc/hlc_bc_best.pt",
                  help="阶段 2a 预热检查点路径；传空串表示不预热、从流形中心冷启动")
  ap.add_argument("--out-dir", default="logs/hlc_ppo")

  # 环境与并行规模
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--iters", type=int, default=1200)
  ap.add_argument("--horizon", type=int, default=24, help="每轮每环境采集步数")
  ap.add_argument("--llc-steps", type=int, default=1, help="每次 HLC 决策步进的底层步数（1=50Hz）")
  ap.add_argument("--episode-length-s", type=float, default=20.0)
  ap.add_argument("--enable-dr", action="store_true", default=False,
                  help="是否开启摩擦/质心/偏置 DR 与外力推搡（首轮对比建议关闭）")

  # PPO 超参
  ap.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 256, 128])
  ap.add_argument("--critic-hidden-dims", type=int, nargs="+", default=[512, 256, 128])
  ap.add_argument("--init-std", type=float, default=0.20)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--min-lr", type=float, default=5e-5)
  ap.add_argument("--max-lr", type=float, default=1e-3)
  ap.add_argument("--desired-kl", type=float, default=0.01)
  ap.add_argument("--gamma", type=float, default=0.99)
  ap.add_argument("--lam", type=float, default=0.95)
  ap.add_argument("--clip-eps", type=float, default=0.2)
  ap.add_argument("--value-coef", type=float, default=1.0)
  ap.add_argument("--ent-coef", type=float, default=0.002)
  ap.add_argument("--ppo-epochs", type=int, default=5)
  ap.add_argument("--num-minibatches", type=int, default=4)
  ap.add_argument("--max-grad-norm", type=float, default=1.0)

  # 双路 Latent BC 风格锚定参数
  ap.add_argument("--bc-weight", type=float, default=0.20,
                  help="初期双路 Latent BC 辅助损失权重 lambda_bc（0 表示关闭双路 BC）")
  ap.add_argument("--bc-weight-end", type=float, default=0.05,
                  help="末期线性退火后的双路 Latent BC 权重")
  ap.add_argument("--bc-batch-size", type=int, default=1024)
  ap.add_argument("--bc-balance-power", type=float, default=0.5)

  # 关键奖励护栏权重（可从命令行覆写调优）
  ap.add_argument("--w-latent-smooth", type=float, default=0.25)
  ap.add_argument("--w-latent-prior", type=float, default=0.02)
  ap.add_argument("--w-action-rate", type=float, default=0.05)

  ap.add_argument("--log-interval", type=int, default=10)
  ap.add_argument("--save-interval", type=int, default=100)
  ap.add_argument("--seed", type=int, default=20261202)
  ap.add_argument("--flush-sleep", type=float, default=0.0)
  args = ap.parse_args()

  configure_torch_backends()
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

  model_dir = Path(args.model_dir)
  actor_path = model_dir / "actor.pt"
  if not actor_path.exists():
    raise FileNotFoundError(f"找不到冻结底座权重: {actor_path}")
  base_sha = sha256_file(actor_path)

  # 1) 加载冻结底座 Decoder
  decoder = FrozenSuperMimicDecoder.from_actor_checkpoint(actor_path, device=device)

  # 2) 加载阶段 0 离线参考库（供流形统计量与双路 Latent BC 锚定）
  ref_cmd = ref_rep = ref_z = ref_probs = None
  latent_mean = latent_std = None
  cmd_mean = torch.zeros(3)
  cmd_std = torch.ones(3)
  if args.ref_path and Path(args.ref_path).exists():
    ref = torch.load(Path(args.ref_path), map_location="cpu", weights_only=False)
    ref_sha = ref.get("base_actor_sha256", "")
    if ref_sha and ref_sha.lower() != base_sha.lower():
      raise ValueError(f"参考库绑定底座不匹配: ref={ref_sha[:12]} vs base={base_sha[:12]}")
    stats = ref["stats"]
    latent_mean = stats["z_mean"].float()
    latent_std = stats["z_std"].float()
    cmd_mean = stats["cmd_mean"].float()
    cmd_std = stats["cmd_std"].float()
    if args.bc_weight > 0.0 or args.bc_weight_end > 0.0:
      ref_rep = ref["rep_state"].float().to(device)
      ref_cmd = ref["cmd"].float().to(device)
      ref_z = ref["z_motion"].float().to(device)
      ref_buckets = classify_velocity_buckets(ref_cmd)
      ref_probs = compute_balanced_sample_probs(ref_buckets, power=args.bc_balance_power)
      print(
        f"[hlc_ppo] 已常驻加载双路 Latent BC 参考库: {ref_rep.shape[0]} 帧 "
        f"(lambda_bc: {args.bc_weight} -> {args.bc_weight_end})",
        flush=True,
      )
  else:
    print("[hlc_ppo] 未提供阶段 0 参考库，将仅使用在线 PPO（关闭双路 BC 与流形先验统计）", flush=True)

  # 3) 构建或加载状态感知 HLC Actor（阶段 2a 无缝热启动）与独立 Critic
  if args.init_hlc and Path(args.init_hlc).exists():
    actor, init_meta = load_hlc_checkpoint(
      args.init_hlc, device=device, expected_base_sha256=base_sha
    )
    actor.reset_std(args.init_std)
    print(
      f"[hlc_ppo] 已从阶段 2a 热启动 HLC: {args.init_hlc} "
      f"(stage={init_meta.get('stage')}, init_std={args.init_std})",
      flush=True,
    )
  else:
    obs_mean, obs_std = extract_rep_state_stats(actor_path)
    actor = StatefulHLCActor(
      cmd_dim=3,
      obs_dim=decoder.obs_dim,
      latent_dim=decoder.latent_dim,
      hidden_dims=tuple(args.hidden_dims),
      init_std=args.init_std,
    ).to(device)
    actor.set_obs_stats(obs_mean, obs_std)
    actor.set_cmd_stats(cmd_mean, cmd_std)
    if latent_mean is not None:
      actor.init_output_bias_from_latent(latent_mean)
    print(f"[hlc_ppo] 冷启动初始化 HLC（流形中心初始化={'ON' if latent_mean is not None else 'OFF'}）", flush=True)

  critic = HLCCritic(
    input_dim=actor.cmd_dim + actor.obs_dim,
    hidden_dims=tuple(args.critic_hidden_dims),
  ).to(device)

  actor_mean_params = [p for n, p in actor.named_parameters() if n != "log_std"]
  all_params = list(actor.parameters()) + list(critic.parameters())
  optimizer = torch.optim.Adam(all_params, lr=args.lr)
  current_lr = args.lr

  # 4) 构建与 exp_sm_3 物理同源的自由速度 mjlab 环境
  env_cfg = make_hlc_velocity_env_cfg(
    num_envs=args.num_envs,
    episode_length_s=args.episode_length_s,
    enable_dr=args.enable_dr,
  )
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=str(device))
  hlc_cfg = HLCVelocityEnvCfg(
    llc_steps=args.llc_steps,
    episode_length_s=args.episode_length_s,
    enable_dr=args.enable_dr,
    w_latent_smooth=args.w_latent_smooth,
    w_latent_prior=args.w_latent_prior,
    w_action_rate=args.w_action_rate,
  )
  vec_env = FrozenDecoderVelocityEnv(
    raw_env,
    decoder,
    hlc_cfg,
    latent_mean=latent_mean,
    latent_std=latent_std,
  )

  # 预分配 GPU Rollout Buffer [T, N, ...]
  T, N = args.horizon, args.num_envs
  buf_cmd = torch.zeros(T, N, 3, device=device)
  buf_rep = torch.zeros(T, N, decoder.obs_dim, device=device)
  buf_u = torch.zeros(T, N, decoder.latent_dim, device=device)
  buf_logp = torch.zeros(T, N, device=device)
  buf_val = torch.zeros(T, N, device=device)
  buf_rew = torch.zeros(T, N, device=device)
  buf_term = torch.zeros(T, N, device=device)
  buf_tout = torch.zeros(T, N, device=device)

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  csv_path = out_dir / "ppo_metrics.csv"
  csv_fields = [
    "iter", "env_steps", "fps", "lr", "lambda_bc", "mean_rew", "vx_mae", "vy_mae", "wz_mae",
    "stand_speed", "tilt_deg", "z_delta", "fall_rate", "std_mean",
    "loss_clip", "loss_val", "loss_ent", "loss_bc", "kl", "grad_ppo", "grad_bc",
  ]
  csv_fh = csv_path.open("w", newline="", encoding="utf-8")
  csv_writer = csv.DictWriter(csv_fh, fieldnames=csv_fields)
  csv_writer.writeheader()

  cmd, rep = vec_env.reset()
  total_env_steps = 0
  best_track_score = float("inf")
  t_start = time.time()
  t_log = t_start

  print(
    f"[hlc_ppo] 启动阶段 2b 训练: envs={N}, horizon={T}, iters={args.iters}, "
    f"llc_steps={args.llc_steps}, enable_dr={args.enable_dr}",
    flush=True,
  )

  for it in range(1, args.iters + 1):
    # -------------------- 1. 在线自由物理 Rollout --------------------
    actor.eval()
    critic.eval()
    step_metrics_acc: dict[str, float] = {}

    with torch.no_grad():
      for t in range(T):
        buf_cmd[t] = cmd
        buf_rep[t] = rep
        u_raw, _, logp = actor.sample(cmd, rep, deterministic=False)
        cmd_n, obs_n = actor.normalize_inputs(cmd, rep)
        val = critic(torch.cat([cmd_n, obs_n], dim=-1))

        next_cmd, next_rep, rew, terminated, time_out, sm = vec_env.step(u_raw)

        buf_u[t] = u_raw
        buf_logp[t] = logp
        buf_val[t] = val
        buf_rew[t] = rew
        buf_term[t] = terminated.float()
        buf_tout[t] = time_out.float()

        for k, v in sm.items():
          step_metrics_acc[k] = step_metrics_acc.get(k, 0.0) + v / T

        cmd, rep = next_cmd, next_rep

      cmd_n, obs_n = actor.normalize_inputs(cmd, rep)
      last_val = critic(torch.cat([cmd_n, obs_n], dim=-1))
      adv, ret = compute_gae(buf_rew, buf_val, last_val, buf_term, buf_tout, args.gamma, args.lam)

    total_env_steps += T * N * args.llc_steps

    # 展平为 [T*N, ...]
    f_cmd = buf_cmd.reshape(-1, 3)
    f_rep = buf_rep.reshape(-1, decoder.obs_dim)
    f_u = buf_u.reshape(-1, decoder.latent_dim)
    f_old_logp = buf_logp.reshape(-1)
    f_old_val = buf_val.reshape(-1)
    f_adv = adv.reshape(-1)
    f_ret = ret.reshape(-1)
    batch_total = f_cmd.shape[0]
    mb_size = batch_total // args.num_minibatches

    # 线性退火双路 Latent BC 权重 lambda_bc
    frac = (it - 1) / max(1, args.iters - 1)
    lambda_bc = args.bc_weight + frac * (args.bc_weight_end - args.bc_weight)

    # -------------------- 2. PPO + 双路 Latent BC 更新 --------------------
    actor.train()
    critic.train()
    acc_clip = acc_val = acc_ent = acc_bc = acc_kl = 0.0
    acc_grad_ppo = acc_grad_bc = 0.0
    grad_probes = 0
    num_updates = 0

    for ep in range(args.ppo_epochs):
      perm = torch.randperm(batch_total, device=device)
      for mb_idx in range(args.num_minibatches):
        idx = perm[mb_idx * mb_size : (mb_idx + 1) * mb_size]
        mb_cmd = f_cmd[idx]
        mb_rep = f_rep[idx]
        mb_u = f_u[idx]
        mb_old_logp = f_old_logp[idx]
        mb_old_val = f_old_val[idx]
        mb_adv = f_adv[idx]
        mb_ret = f_ret[idx]
        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

        # 第 1 路：在线 PPO 损失（L_clip + c_v * L_V + c_ent * L_ent）
        new_logp, entropy, _, _ = actor.evaluate(mb_cmd, mb_rep, mb_u)
        log_ratio = (new_logp - mb_old_logp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

        surr1 = ratio * mb_adv
        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv
        loss_clip = -torch.min(surr1, surr2).mean()

        mb_cmd_n, mb_obs_n = actor.normalize_inputs(mb_cmd, mb_rep)
        val_pred = critic(torch.cat([mb_cmd_n, mb_obs_n], dim=-1))
        val_clipped = mb_old_val + (val_pred - mb_old_val).clamp(-args.clip_eps, args.clip_eps)
        loss_val = 0.5 * torch.max(
          (val_pred - mb_ret).square(), (val_clipped - mb_ret).square()
        ).mean()

        loss_ent = -entropy.mean()
        loss_ppo = loss_clip + args.value_coef * loss_val + args.ent_coef * loss_ent

        # 第 2 路：离线参考库 Latent BC 风格锚定损失（仅作用在确定性均值头）
        if ref_cmd is not None and lambda_bc > 0.0:
          ref_idx = torch.multinomial(ref_probs, args.bc_batch_size, replacement=True)
          z_ref_pred = actor.mean_latent(ref_cmd[ref_idx], ref_rep[ref_idx])
          loss_bc = F.mse_loss(z_ref_pred, ref_z[ref_idx])
        else:
          loss_bc = torch.zeros((), device=device)

        # 每轮首次 minibatch 诊断两路梯度范数，方便直接监控风格锚定与任务梯度的平衡
        if ep == 0 and mb_idx == 0 and ref_cmd is not None and lambda_bc > 0.0:
          optimizer.zero_grad(set_to_none=True)
          loss_ppo.backward(retain_graph=True)
          acc_grad_ppo += _grad_norm(actor_mean_params)
          optimizer.zero_grad(set_to_none=True)
          (lambda_bc * loss_bc).backward(retain_graph=True)
          acc_grad_bc += _grad_norm(actor_mean_params)
          grad_probes += 1

        loss_total = loss_ppo + lambda_bc * loss_bc
        optimizer.zero_grad(set_to_none=True)
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(all_params, args.max_grad_norm)
        optimizer.step()

        # 自适应 KL 步长调节（与 rsl_rl PPO 保持一致）
        if args.desired_kl > 0.0:
          if approx_kl > args.desired_kl * 2.0:
            current_lr = max(args.min_lr, current_lr / 1.5)
          elif approx_kl < args.desired_kl * 0.5 and approx_kl > 0.0:
            current_lr = min(args.max_lr, current_lr * 1.5)
          for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        acc_clip += float(loss_clip.item())
        acc_val += float(loss_val.item())
        acc_ent += float(loss_ent.item())
        acc_bc += float(loss_bc.item())
        acc_kl += approx_kl
        num_updates += 1

    # -------------------- 3. 日志记录与版本化保存 --------------------
    mean_rew = float(buf_rew.mean().item())
    std_mean = float(actor.current_std().mean().item())
    track_score = (
      step_metrics_acc["vx_mae"]
      + step_metrics_acc["vy_mae"]
      + 0.5 * step_metrics_acc["wz_mae"]
      + 2.0 * step_metrics_acc["fall_rate"]
    )

    if it == 1 or it % args.log_interval == 0 or it == args.iters:
      dt_log = max(1e-3, time.time() - t_log)
      steps_in_window = (1 if it == 1 else args.log_interval) * T * N * args.llc_steps
      fps = steps_in_window / dt_log
      t_log = time.time()

      row = {
        "iter": it,
        "env_steps": total_env_steps,
        "fps": round(fps, 1),
        "lr": round(current_lr, 6),
        "lambda_bc": round(lambda_bc, 4),
        "mean_rew": round(mean_rew, 4),
        "vx_mae": round(step_metrics_acc["vx_mae"], 4),
        "vy_mae": round(step_metrics_acc["vy_mae"], 4),
        "wz_mae": round(step_metrics_acc["wz_mae"], 4),
        "stand_speed": round(step_metrics_acc["stand_speed"], 4),
        "tilt_deg": round(step_metrics_acc["tilt_deg"], 2),
        "z_delta": round(step_metrics_acc["z_delta"], 4),
        "fall_rate": round(step_metrics_acc["fall_rate"], 5),
        "std_mean": round(std_mean, 4),
        "loss_clip": round(acc_clip / num_updates, 5),
        "loss_val": round(acc_val / num_updates, 5),
        "loss_ent": round(acc_ent / num_updates, 4),
        "loss_bc": round(acc_bc / num_updates, 5),
        "kl": round(acc_kl / num_updates, 5),
        "grad_ppo": round(acc_grad_ppo / max(1, grad_probes), 4),
        "grad_bc": round(acc_grad_bc / max(1, grad_probes), 4),
      }
      csv_writer.writerow(row)
      csv_fh.flush()
      print(
        f"[hlc_ppo] it {it:04d}/{args.iters} | rew={row['mean_rew']:+.3f} "
        f"mae=({row['vx_mae']:.3f},{row['vy_mae']:.3f},{row['wz_mae']:.3f}) "
        f"stand={row['stand_speed']:.3f} tilt={row['tilt_deg']:.1f}° "
        f"fall={row['fall_rate']:.4f} | bc={row['loss_bc']:.4f} "
        f"g_ppo/bc={row['grad_ppo']:.3f}/{row['grad_bc']:.3f} "
        f"std={row['std_mean']:.3f} kl={row['kl']:.4f} fps={row['fps']:.0f}",
        flush=True,
      )

    # 跟踪综合最优并周期保存版本化检查点（适配云端平台上传）
    if it >= 50 and track_score < best_track_score and step_metrics_acc["fall_rate"] < 0.01:
      best_track_score = track_score
      save_hlc_checkpoint(
        out_dir / "hlc_ppo_best.pt",
        actor,
        stage="2b_ppo",
        base_actor_path=actor_path,
        base_actor_sha256=base_sha,
        critic=critic,
        metrics={"iter": it, "mean_rew": mean_rew, **step_metrics_acc},
        extra={
          "enable_dr": args.enable_dr,
          "llc_steps": args.llc_steps,
          "bc_weight": args.bc_weight,
          "bc_weight_end": args.bc_weight_end,
          "init_hlc": args.init_hlc,
        },
      )

    if it % args.save_interval == 0 or it == args.iters:
      save_hlc_checkpoint(
        out_dir / "hlc_ppo.pt",
        actor,
        stage="2b_ppo",
        base_actor_path=actor_path,
        base_actor_sha256=base_sha,
        critic=critic,
        metrics={"iter": it, "mean_rew": mean_rew, **step_metrics_acc},
        extra={
          "enable_dr": args.enable_dr,
          "llc_steps": args.llc_steps,
          "bc_weight": args.bc_weight,
          "bc_weight_end": args.bc_weight_end,
          "init_hlc": args.init_hlc,
        },
        version_step=it,
      )

  csv_fh.close()
  raw_env.close()

  summary = {
    "elapsed_s": round(time.time() - t_start, 2),
    "total_env_steps": total_env_steps,
    "best_track_score": round(best_track_score, 4),
    "out_dir": str(out_dir),
    "final_metrics": step_metrics_acc,
  }
  (out_dir / "ppo_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
  )
  print(f"[hlc_ppo] 阶段 2b 完成 ({summary['elapsed_s']}s) -> {out_dir / 'hlc_ppo.pt'}", flush=True)

  if args.flush_sleep > 0:
    print(f"[hlc_ppo] 等待 {args.flush_sleep:.0f}s 供云端上传队列排空...", flush=True)
    time.sleep(args.flush_sleep)
  return 0


if __name__ == "__main__":
  sys.exit(main())
