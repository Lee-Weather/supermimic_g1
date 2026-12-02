"""阶段 2a：纯监督状态感知 Latent BC 预热脚本。

将 `exp_sm_3` 特权教师 `encoders.motion`（看未来 10 帧参考动作）蒸馏到只看
当前本体状态 `rep_state[68]` 与 3 维速度指令 `cmd[3]` 的学生网络 `StatefulHLCActor`：

    L_2a = MSE(tanh(mu_HLC(cmd, rep_state)), z_motion_ref)
         + w_act * MSE(Decoder_frozen(z_pred, obs_norm), Decoder_frozen(z_motion_ref, obs_norm))

特点：
- 不跑物理仿真，纯 PyTorch GPU 训练 60~100 epoch 仅需 ~1–2 分钟；
- 按完整 `clip_id` 切分训练/验证集，杜绝相邻帧数据泄漏；
- 按 6 类运动桶（站立 / 直行 / 后退 / 左移 / 右移 / 原地转）平衡采样；
- 产出的 `hlc_bc_best.pt` 既可直接进入 `mjlab` 回放作为“纯监督零 RL 基线”，
  也可原封不动作为阶段 2b PPO 的热启动 Actor 均值主干。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from supermimic.hlc.networks import (
  FrozenSuperMimicDecoder,
  StatefulHLCActor,
  extract_rep_state_stats,
  save_hlc_checkpoint,
  sha256_file,
)


def classify_velocity_buckets(cmd: torch.Tensor) -> torch.Tensor:
  """将每帧速度标签划入 6 个互斥运动类别（用于平衡采样与分桶评估）。

  0: stand    (|vx|<0.08, |vy|<0.08, |wz|<0.15)
  1: backward (vx < -0.15)
  2: left     (vy > 0.15)
  3: right    (vy < -0.15)
  4: turn     (|wz| > 0.40)
  5: forward  (其余直行/慢走)
  """
  vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
  bucket = torch.full((cmd.shape[0],), 5, dtype=torch.long, device=cmd.device)
  is_turn = wz.abs() > 0.40
  is_left = vy > 0.15
  is_right = vy < -0.15
  is_back = vx < -0.15
  is_stand = (vx.abs() < 0.08) & (vy.abs() < 0.08) & (wz.abs() < 0.15)

  bucket[is_turn] = 4
  bucket[is_left] = 2
  bucket[is_right] = 3
  bucket[is_back] = 1
  bucket[is_stand] = 0
  return bucket


BUCKET_NAMES = ("stand", "backward", "left", "right", "turn", "forward")


def split_clips_train_val(
  clip_ids: torch.Tensor, val_ratio: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
  """按完整片段 ID 划分训练/验证样本掩码，防止同片段相邻帧泄漏。"""
  unique_clips = torch.unique(clip_ids).cpu().numpy()
  rng = np.random.default_rng(seed)
  rng.shuffle(unique_clips)
  n_val = max(1, int(round(len(unique_clips) * val_ratio))) if len(unique_clips) > 1 else 0
  val_set = set(int(c) for c in unique_clips[:n_val])
  val_mask = torch.tensor([int(c) in val_set for c in clip_ids.cpu().tolist()], dtype=torch.bool)
  train_mask = ~val_mask
  return train_mask, val_mask


def compute_balanced_sample_probs(buckets: torch.Tensor, power: float = 0.5) -> torch.Tensor:
  """按类别帧数反比的 `power` 次方计算采样概率（`power=0` 均匀，`power=1` 完全均等桶）。"""
  counts = torch.bincount(buckets, minlength=len(BUCKET_NAMES)).float().clamp(min=1.0)
  inv_w = counts.pow(-power)
  sample_w = inv_w[buckets]
  return sample_w / sample_w.sum()


@torch.no_grad()
def evaluate_bc(
  actor: StatefulHLCActor,
  decoder: FrozenSuperMimicDecoder,
  cmd: torch.Tensor,
  rep_state: torch.Tensor,
  z_ref: torch.Tensor,
  act_ref: torch.Tensor,
  batch_size: int = 4096,
) -> dict[str, float]:
  """在验证集上评估 Latent MSE、余弦相似度、29 维动作 MAE 以及分桶动作误差。"""
  actor.eval()
  n = cmd.shape[0]
  z_preds, act_preds = [], []
  for lo in range(0, n, batch_size):
    hi = min(n, lo + batch_size)
    z_p = actor.mean_latent(cmd[lo:hi], rep_state[lo:hi])
    a_p = decoder(z_p, rep_state[lo:hi])
    z_preds.append(z_p)
    act_preds.append(a_p)
  z_pred = torch.cat(z_preds, dim=0)
  act_pred = torch.cat(act_preds, dim=0)

  z_mse = float(F.mse_loss(z_pred, z_ref).item())
  z_cos = float(F.cosine_similarity(z_pred, z_ref, dim=-1).mean().item())
  act_mse = float(F.mse_loss(act_pred, act_ref).item())
  act_mae = float((act_pred - act_ref).abs().mean().item())

  metrics: dict[str, float] = {
    "val_z_mse": z_mse,
    "val_z_cos": z_cos,
    "val_act_mse": act_mse,
    "val_act_mae": act_mae,
  }
  buckets = classify_velocity_buckets(cmd)
  for idx, name in enumerate(BUCKET_NAMES):
    mask = buckets == idx
    if bool(mask.any()):
      metrics[f"val_act_mae_{name}"] = float((act_pred[mask] - act_ref[mask]).abs().mean().item())
  return metrics


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--ref-path", default="logs/hlc_ref/hlc_ref_exp_sm_3.pt")
  ap.add_argument("--model-dir", default="models/g1_walk90_motion_30k_20261201")
  ap.add_argument("--out-dir", default="logs/hlc_pretrain_bc")
  ap.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 256, 128])
  ap.add_argument("--epochs", type=int, default=80)
  ap.add_argument("--batch-size", type=int, default=1024)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--weight-decay", type=float, default=1e-4)
  ap.add_argument("--action-loss-weight", type=float, default=0.5,
                  help="冻结 decoder 动作重建损失权重 w_act（0 表示仅用纯 Latent MSE）")
  ap.add_argument("--balance-power", type=float, default=0.5,
                  help="类别平衡采样指数（0=原始分布，0.5=平方根平衡，1.0=完全均衡）")
  ap.add_argument("--cmd-noise", type=float, default=0.03, help="训练期速度指令高斯微扰标准差")
  ap.add_argument("--obs-noise", type=float, default=0.02, help="训练期归一化本体状态高斯微扰标准差")
  ap.add_argument("--val-ratio", type=float, default=0.10)
  ap.add_argument("--init-std", type=float, default=0.20, help="写入 checkpoint 的初始 PPO 探索 std")
  ap.add_argument("--seed", type=int, default=20261202)
  ap.add_argument("--flush-sleep", type=float, default=0.0)
  args = ap.parse_args()

  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

  ref_path = Path(args.ref_path)
  actor_path = Path(args.model_dir) / "actor.pt"
  if not ref_path.exists():
    raise FileNotFoundError(f"找不到阶段 0 配对库: {ref_path}")
  if not actor_path.exists():
    raise FileNotFoundError(f"找不到冻结底座权重: {actor_path}")

  base_sha = sha256_file(actor_path)
  ref = torch.load(ref_path, map_location="cpu", weights_only=False)
  ref_sha = ref.get("base_actor_sha256", "")
  if ref_sha and ref_sha.lower() != base_sha.lower():
    raise ValueError(
      f"配对库绑定底座与当前 model-dir 不一致: ref={ref_sha[:12]} vs base={base_sha[:12]}"
    )

  rep_all = ref["rep_state"].float()
  cmd_all = ref["cmd"].float()
  z_all = ref["z_motion"].float()
  clip_all = ref["clip_id"].long()
  stats = ref["stats"]
  print(
    f"[hlc_bc] 加载配对库 {ref_path}: N={rep_all.shape[0]} 帧, clips={ref['num_clips']}, "
    f"window_mode={ref.get('cmd_window_mode', 'unknown')}",
    flush=True,
  )

  # 按完整片段划分训练/验证集
  train_mask, val_mask = split_clips_train_val(clip_all, args.val_ratio, args.seed)
  tr_rep, tr_cmd, tr_z = rep_all[train_mask].to(device), cmd_all[train_mask].to(device), z_all[train_mask].to(device)
  va_rep, va_cmd, va_z = rep_all[val_mask].to(device), cmd_all[val_mask].to(device), z_all[val_mask].to(device)
  print(f"[hlc_bc] 切分完成: train={tr_rep.shape[0]} 帧, val={va_rep.shape[0]} 帧", flush=True)

  # 加载冻结底座并预计算教师对应的 29 维参考动作（加速训练期 L_act）
  decoder = FrozenSuperMimicDecoder.from_actor_checkpoint(actor_path, device=device)
  with torch.no_grad():
    tr_act_ref = torch.cat(
      [decoder(tr_z[i : i + 4096], tr_rep[i : i + 4096]) for i in range(0, tr_z.shape[0], 4096)],
      dim=0,
    )
    va_act_ref = torch.cat(
      [decoder(va_z[i : i + 4096], va_rep[i : i + 4096]) for i in range(0, va_z.shape[0], 4096)],
      dim=0,
    )

  # 构建状态感知 HLC 学生网络，并注入归一化统计量与流形中心初值
  obs_mean, obs_std = extract_rep_state_stats(actor_path)
  actor = StatefulHLCActor(
    cmd_dim=3,
    obs_dim=decoder.obs_dim,
    latent_dim=decoder.latent_dim,
    hidden_dims=tuple(args.hidden_dims),
    init_std=args.init_std,
  ).to(device)
  actor.set_obs_stats(obs_mean, obs_std)
  actor.set_cmd_stats(stats["cmd_mean"], stats["cmd_std"])
  actor.init_output_bias_from_latent(stats["z_mean"])

  # 仅优化 HLC 主干参数（阶段 2a 不更新 PPO 探索方差 log_std）
  actor.log_std.requires_grad_(False)
  train_params = [p for p in actor.parameters() if p.requires_grad]
  optimizer = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

  # 类别平衡采样概率
  tr_buckets = classify_velocity_buckets(tr_cmd)
  sample_probs = compute_balanced_sample_probs(tr_buckets, power=args.balance_power)
  steps_per_epoch = max(1, tr_rep.shape[0] // args.batch_size)

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  best_score = float("inf")
  best_metrics: dict[str, float] = {}
  t0 = time.time()

  for epoch in range(1, args.epochs + 1):
    actor.train()
    loss_z_sum = 0.0
    loss_act_sum = 0.0

    for _ in range(steps_per_epoch):
      idx = torch.multinomial(sample_probs, args.batch_size, replacement=True)
      b_cmd = tr_cmd[idx]
      b_rep = tr_rep[idx]
      b_z = tr_z[idx]
      b_act = tr_act_ref[idx]

      # 输入微扰：在原始 cmd 和标准化 obs 尺度上施加小噪声，提升闭环鲁棒性
      if args.cmd_noise > 0.0:
        b_cmd_in = b_cmd + args.cmd_noise * torch.randn_like(b_cmd)
      else:
        b_cmd_in = b_cmd
      if args.obs_noise > 0.0:
        b_rep_in = b_rep + args.obs_noise * (actor.obs_std + 1e-2) * torch.randn_like(b_rep)
      else:
        b_rep_in = b_rep

      z_pred = actor.mean_latent(b_cmd_in, b_rep_in)
      loss_z = F.mse_loss(z_pred, b_z)

      if args.action_loss_weight > 0.0:
        # 梯度穿过冻结 decoder 回传给 z_pred -> HLC；obs_norm 用干净状态
        obs_norm_clean = decoder.normalize_obs(b_rep)
        act_pred = decoder.decode_from_norm_obs(z_pred, obs_norm_clean)
        loss_act = F.mse_loss(act_pred, b_act)
        loss = loss_z + args.action_loss_weight * loss_act
      else:
        loss_act = torch.zeros((), device=device)
        loss = loss_z

      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
      optimizer.step()

      loss_z_sum += float(loss_z.item())
      loss_act_sum += float(loss_act.item())

    scheduler.step()

    if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
      val_m = evaluate_bc(actor, decoder, va_cmd, va_rep, va_z, va_act_ref)
      tr_lz = loss_z_sum / steps_per_epoch
      tr_la = loss_act_sum / steps_per_epoch
      score = val_m["val_act_mae"] if args.action_loss_weight > 0.0 else val_m["val_z_mse"]
      is_best = score < best_score
      if is_best:
        best_score = score
        best_metrics = {"epoch": epoch, "train_z_mse": tr_lz, "train_act_mse": tr_la, **val_m}
        # 保存前恢复 log_std 可训练标记，方便阶段 2b 直接加载
        actor.log_std.requires_grad_(True)
        save_hlc_checkpoint(
          out_dir / "hlc_bc_best.pt",
          actor,
          stage="2a_bc",
          base_actor_path=actor_path,
          base_actor_sha256=base_sha,
          metrics=best_metrics,
          extra={
            "ref_path": str(ref_path),
            "action_loss_weight": args.action_loss_weight,
            "balance_power": args.balance_power,
            "latent_stats": {
              "z_mean": stats["z_mean"],
              "z_std": stats["z_std"],
              "z_stand_mean": stats["z_stand_mean"],
              "dz_l2_mean": stats["dz_l2_mean"],
              "dz_l2_p95": stats["dz_l2_p95"],
            },
          },
          version_step=epoch,
        )
        actor.log_std.requires_grad_(False)

      bucket_txt = " ".join(
        f"{b}={val_m[f'val_act_mae_{b}']:.3f}"
        for b in BUCKET_NAMES
        if f"val_act_mae_{b}" in val_m
      )
      print(
        f"[hlc_bc] ep {epoch:03d}/{args.epochs} | tr_z={tr_lz:.4f} tr_act={tr_la:.4f} | "
        f"val_z={val_m['val_z_mse']:.4f} cos={val_m['val_z_cos']:.4f} "
        f"val_act_mae={val_m['val_act_mae']:.4f} | {bucket_txt}"
        + (" ★best" if is_best else ""),
        flush=True,
      )

  # 最终写一份汇总 json 与定稿权重
  actor.log_std.requires_grad_(True)
  save_hlc_checkpoint(
    out_dir / "hlc_bc_last.pt",
    actor,
    stage="2a_bc",
    base_actor_path=actor_path,
    base_actor_sha256=base_sha,
    metrics=best_metrics,
    extra={"ref_path": str(ref_path)},
    version_step=args.epochs,
  )
  summary = {
    "elapsed_s": round(time.time() - t0, 2),
    "best_metrics": best_metrics,
    "out_dir": str(out_dir),
  }
  (out_dir / "bc_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
  )
  print(f"[hlc_bc] 阶段 2a 完成 ({summary['elapsed_s']}s) -> {out_dir / 'hlc_bc_best.pt'}", flush=True)

  if args.flush_sleep > 0:
    print(f"[hlc_bc] 等待 {args.flush_sleep:.0f}s 供云端上传队列排空...", flush=True)
    time.sleep(args.flush_sleep)
  return 0


if __name__ == "__main__":
  sys.exit(main())
