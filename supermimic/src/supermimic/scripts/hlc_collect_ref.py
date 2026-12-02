"""阶段 0：基于冻结 `exp_sm_3` 底座的离线配对数据采集与 Latent 流形体检脚本。

核心工作流程：
1. 在 mjlab 真实物理环境中并行加载全部 90 条 `walk_only` 片段（每条片段独占 1 个 env，
   100% 确定性遍历，不漏短片段）。
2. 用冻结的 `exp_sm_3`（`motion` 教师 + `decoder`）驱动机器人完整跟踪每条片段。
   - 第 0 趟：无扰动干净 rollout；
   - 第 1..K-1 趟（若 `--num-passes > 1`）：施加轻微动作噪声（`--perturb-std`），让教师
     同时示范“轻微偏离后的纠偏隐变量”，提升阶段 2a/2b 抗分布偏移能力。
3. 在同一控制步 t 打包三元组：
   - `rep_state[N, 68]`：当前时刻 t 的真实物理本体状态（广义坐标）；
   - `cmd[N, 3]`：该帧在当前片段内的局部平均体坐标系速度 `[vx, vy, wz]`（**不做 conservative 钳位**）；
   - `z_motion[N, 32]`：教师 `encoders.motion` 看未来 10 帧参考动作编码出的 `tanh` 隐变量。
4. 离线计算流形体检指标（均值、标准差、站立中心、相邻步长 `||Δz||`、PCA 有效维度与速度桶占比），
   保存为单文件 `.pt`（并按需等待云端 watcher 上传）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.hlc.networks import (
  FrozenMotionTeacher,
  FrozenSuperMimicDecoder,
  sha256_file,
)
from supermimic.representations import extract_actor_goal
from supermimic.utils.gencoord_helpers import compute_gencoord_state


def _clip_bounds(motion_ends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """根据 `motion_ends` 计算每条片段的 `[start, end)` 帧区间。"""
  ends = motion_ends.long()
  starts = torch.zeros_like(ends)
  if ends.numel() > 1:
    starts[1:] = ends[:-1]
  return starts, ends


def _compute_clip_bounded_cmd(
  motion,
  frames: torch.Tensor,
  clip_starts: torch.Tensor,
  clip_ends: torch.Tensor,
  robot_quat: torch.Tensor,
  window_frames: int,
  window_mode: str,
) -> torch.Tensor:
  """计算不跨片段边界且不截断量程的真实体坐标系速度标签 `[vx, vy, wz]`。"""
  if window_frames <= 1:
    idx = frames.unsqueeze(-1)
  elif window_mode == "lookahead":
    # 前瞻窗口 [t, t + window_frames - 1]：在起步/刹车/转向瞬间与教师未来视野更对齐
    offsets = torch.arange(window_frames, device=frames.device, dtype=torch.long)
    idx = frames.unsqueeze(-1) + offsets
  else:
    # 居中窗口 [t - half, t + half]：与原版 task_spec.py 口径一致
    half = window_frames // 2
    offsets = torch.arange(window_frames, device=frames.device, dtype=torch.long) - half
    idx = frames.unsqueeze(-1) + offsets

  # 严格限制在各自 clip 边界内，杜绝相邻片段速度混入
  lo = clip_starts.unsqueeze(-1)
  hi = (clip_ends - 1).unsqueeze(-1)
  idx = torch.maximum(torch.minimum(idx, hi), lo)

  lin_vel_w = motion.root_lin_vel_w[idx].mean(dim=1)
  ang_vel_w = motion.root_ang_vel_w[idx].mean(dim=1)
  v_b = quat_apply_inverse(robot_quat, lin_vel_w)
  w_b = quat_apply_inverse(robot_quat, ang_vel_w)
  return torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1)


def _reset_envs_to_clip_starts(
  env: ManagerBasedRlEnv,
  mcmd,
  clip_starts: torch.Tensor,
) -> dict[str, torch.Tensor]:
  """将全部并行环境确定性地初始化到各自对应片段的第 0 帧。"""
  obs_dict, _ = env.reset()
  all_ids = torch.arange(env.num_envs, device=env.device)
  mcmd.set_time_steps(all_ids, clip_starts)

  root_pos = mcmd.motion.root_pos_w[clip_starts] + env.scene.env_origins[all_ids]
  root_ori = mcmd.motion.root_quat_w[clip_starts]
  root_lin_vel = mcmd.motion.root_lin_vel_w[clip_starts]
  root_ang_vel = mcmd.motion.root_ang_vel_w[clip_starts]
  joint_pos = mcmd.motion.joint_pos[clip_starts].clone()
  joint_vel = mcmd.motion.joint_vel[clip_starts].clone()

  mcmd._write_reference_state_to_sim(
    all_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
  )
  env.sim.forward()
  mcmd.update_relative_body_poses()
  env.episode_length_buf.zero_()
  obs_dict = env.observation_manager.compute()
  return obs_dict


def compute_manifold_stats(
  z_all: torch.Tensor,
  cmd_all: torch.Tensor,
  dz_list: list[torch.Tensor],
) -> dict:
  """计算阶段 0 Latent 流形体检报告，用于初始化与先验/平滑权重标定。"""
  z_f = z_all.float()
  cmd_f = cmd_all.float()

  z_mean = z_f.mean(dim=0)
  z_std = z_f.std(dim=0)
  z_min = z_f.min(dim=0).values
  z_max = z_f.max(dim=0).values

  # PCA 主成分方差解释率（评估 32 维潜空间的有效自由度）
  z_centered = z_f - z_mean
  cov = (z_centered.T @ z_centered) / max(1, z_f.shape[0] - 1)
  eigvals = torch.linalg.eigvalsh(cov).flip(0).clamp(min=0.0)
  var_ratio = eigvals / eigvals.sum().clamp(min=1e-12)
  cum_var = torch.cumsum(var_ratio, dim=0)
  eff_dim_90 = int((cum_var < 0.90).sum().item()) + 1
  eff_dim_95 = int((cum_var < 0.95).sum().item()) + 1

  # 站立片段中心
  is_stand = (cmd_f[:, 0].abs() < 0.08) & (cmd_f[:, 1].abs() < 0.08) & (cmd_f[:, 2].abs() < 0.15)
  z_stand_mean = z_f[is_stand].mean(dim=0) if bool(is_stand.any()) else z_mean.clone()

  # 相邻帧真实步长分布
  if dz_list:
    dz_all = torch.cat(dz_list, dim=0).float()
    dz_l2_mean = float(dz_all.mean().item())
    dz_l2_p95 = float(torch.quantile(dz_all, 0.95).item())
    dz_rms = float((dz_all / np.sqrt(z_f.shape[1])).mean().item())
  else:
    dz_l2_mean = dz_l2_p95 = dz_rms = 0.0

  # 速度通道分桶统计
  n = max(1, cmd_f.shape[0])
  buckets = {
    "stand": float(is_stand.float().mean().item()),
    "forward_gt_0.15": float((cmd_f[:, 0] > 0.15).float().mean().item()),
    "backward_lt_-0.15": float((cmd_f[:, 0] < -0.15).float().mean().item()),
    "left_vy_gt_0.15": float((cmd_f[:, 1] > 0.15).float().mean().item()),
    "right_vy_lt_-0.15": float((cmd_f[:, 1] < -0.15).float().mean().item()),
    "turn_abs_wz_gt_0.4": float((cmd_f[:, 2].abs() > 0.4).float().mean().item()),
  }

  return {
    "num_samples": int(z_f.shape[0]),
    "z_mean": z_mean.cpu(),
    "z_std": z_std.cpu(),
    "z_min": z_min.cpu(),
    "z_max": z_max.cpu(),
    "z_stand_mean": z_stand_mean.cpu(),
    "cmd_mean": cmd_f.mean(dim=0).cpu(),
    "cmd_std": cmd_f.std(dim=0).cpu(),
    "cmd_min": cmd_f.min(dim=0).values.cpu(),
    "cmd_max": cmd_f.max(dim=0).values.cpu(),
    "pca_var_ratio": var_ratio.cpu(),
    "pca_eff_dim_90": eff_dim_90,
    "pca_eff_dim_95": eff_dim_95,
    "dz_l2_mean": dz_l2_mean,
    "dz_l2_p95": dz_l2_p95,
    "dz_per_dim_rms": dz_rms,
    "velocity_buckets": buckets,
    "total_frames_checked": n,
  }


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--task-id", default="SuperMimic-GenCoord-G1")
  ap.add_argument("--model-dir", default="models/g1_walk90_motion_30k_20261201")
  ap.add_argument("--motion-file", default="datasets/walk_only/packed")
  ap.add_argument("--out-path", default="logs/hlc_ref/hlc_ref_exp_sm_3.pt")
  ap.add_argument("--num-passes", type=int, default=2,
                  help="遍历 90 条片段的趟数（第 0 趟纯净，后续趟施加轻微动作扰动）")
  ap.add_argument("--perturb-std", type=float, default=0.05,
                  help="第 1..K-1 趟施加给教师输出动作的高斯扰动标准差")
  ap.add_argument("--window-frames", type=int, default=25,
                  help="体坐标系速度标签平滑窗口帧数（50 Hz 下 25 帧 = 0.5 s）")
  ap.add_argument("--cmd-window-mode", choices=("lookahead", "centered"), default="lookahead",
                  help="速度标签窗口方向：lookahead=[t,t+W-1]（推荐）或 centered=[t-W/2,t+W/2]")
  ap.add_argument("--flush-sleep", type=float, default=0.0)
  args = ap.parse_args()

  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  model_dir = Path(args.model_dir)
  actor_path = model_dir / "actor.pt"
  if not actor_path.exists():
    raise FileNotFoundError(f"找不到冻结底座权重: {actor_path}")
  base_sha = sha256_file(actor_path)

  # 先探测数据集片段总数，以便为每条片段分配 1 个并行 env 一次性遍历
  probe_cfg = load_env_cfg(args.task_id, play=True)
  probe_cfg.commands["motion"].motion_file = args.motion_file
  probe_cfg.scene.num_envs = 1
  probe_env = ManagerBasedRlEnv(cfg=probe_cfg, device=device)
  num_clips = int(probe_env.command_manager.get_term("motion").motion.motion_ends.numel())
  clip_names = list(probe_env.command_manager.get_term("motion").motion.motion_names)
  probe_env.close()
  print(f"[hlc_collect] 检测到 {num_clips} 条参考片段，启动 {num_clips} 并行环境采集", flush=True)

  # 构建正式采集环境：关闭随机初始偏移与推力，确保从第 0 帧干净跟踪每条片段
  env_cfg = load_env_cfg(args.task_id, play=True)
  env_cfg.scene.num_envs = num_clips
  env_cfg.episode_length_s = 1.0e6
  env_cfg.commands["motion"].motion_file = args.motion_file
  env_cfg.commands["motion"].pose_range = {}
  env_cfg.commands["motion"].velocity_range = {}
  env_cfg.commands["motion"].joint_position_range = (0.0, 0.0)
  env_cfg.commands["motion"].sampling_mode = "start"
  env_cfg.events = {}

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  mcmd = env.command_manager.get_term("motion")
  clip_starts, clip_ends = _clip_bounds(mcmd.motion.motion_ends)
  clip_lengths = clip_ends - clip_starts
  max_len = int(clip_lengths.max().item())
  clip_ids_vec = torch.arange(num_clips, dtype=torch.long, device=device)

  decoder = FrozenSuperMimicDecoder.from_actor_checkpoint(actor_path, device=device)
  teacher = FrozenMotionTeacher.from_actor_checkpoint(actor_path, device=device)
  print(
    f"[hlc_collect] 已加载冻结底座 {actor_path} (sha256={base_sha[:12]}), "
    f"max_clip_len={max_len} 帧 ({max_len * 0.02:.2f}s)",
    flush=True,
  )

  rep_chunks: list[torch.Tensor] = []
  cmd_chunks: list[torch.Tensor] = []
  z_chunks: list[torch.Tensor] = []
  clip_chunks: list[torch.Tensor] = []
  frame_chunks: list[torch.Tensor] = []
  pass_chunks: list[torch.Tensor] = []
  dz_chunks: list[torch.Tensor] = []

  dropped_falls = 0
  t0 = time.time()

  for pass_idx in range(args.num_passes):
    obs_dict = _reset_envs_to_clip_starts(env, mcmd, clip_starts)
    active = torch.ones(num_clips, dtype=torch.bool, device=device)
    prev_z: torch.Tensor | None = None
    prev_active: torch.Tensor | None = None
    pass_frames = 0

    for step in range(max_len):
      cur_frames = mcmd.time_steps.clone()
      in_clip = active & (cur_frames < clip_ends - 1)
      if not bool(in_clip.any()):
        break

      full_state = obs_dict["full_state"].to(device)
      rep_state = compute_gencoord_state(full_state)
      actor_goal = extract_actor_goal(obs_dict["goal"].to(device))
      robot_quat = full_state[:, 3:7]

      cmd_true = _compute_clip_bounded_cmd(
        mcmd.motion,
        cur_frames,
        clip_starts,
        clip_ends,
        robot_quat,
        args.window_frames,
        args.cmd_window_mode,
      )
      with torch.no_grad():
        z_motion = teacher.encode(actor_goal)
        actions = decoder(z_motion, rep_state)

      # 仅保留仍在片段内且未摔倒的环境样本
      sel = in_clip
      rep_chunks.append(rep_state[sel].cpu().to(torch.float32))
      cmd_chunks.append(cmd_true[sel].cpu().to(torch.float32))
      z_chunks.append(z_motion[sel].cpu().to(torch.float32))
      clip_chunks.append(clip_ids_vec[sel].cpu().to(torch.int16))
      frame_chunks.append((cur_frames[sel] - clip_starts[sel]).cpu().to(torch.int32))
      pass_chunks.append(torch.full((int(sel.sum().item()),), pass_idx, dtype=torch.int8))
      pass_frames += int(sel.sum().item())

      if prev_z is not None and prev_active is not None:
        both = sel & prev_active
        if bool(both.any()):
          dz_chunks.append((z_motion[both] - prev_z[both]).norm(dim=-1).cpu())
      prev_z = z_motion.clone()
      prev_active = sel.clone()

      # 第 1..K-1 趟对执行动作加极小噪声，让教师示范微偏离后的纠偏 z_motion
      step_actions = actions
      if pass_idx > 0 and args.perturb_std > 0.0:
        step_actions = actions + args.perturb_std * torch.randn_like(actions)

      obs_dict, _, terminated, truncated, _ = env.step(step_actions)
      failed = terminated.bool() & (~truncated.bool())
      newly_failed = active & failed
      if bool(newly_failed.any()):
        dropped_falls += int(newly_failed.sum().item())
        active = active & (~newly_failed)
      # 播到片段末尾的环境停止记录
      active = active & (mcmd.time_steps < clip_ends - 1)

    print(
      f"[hlc_collect] pass {pass_idx}/{args.num_passes}: 采集 {pass_frames} 帧 "
      f"(累计摔倒截断 {dropped_falls} 次)",
      flush=True,
    )

  env.close()

  rep_all = torch.cat(rep_chunks, dim=0)
  cmd_all = torch.cat(cmd_chunks, dim=0)
  z_all = torch.cat(z_chunks, dim=0)
  clip_all = torch.cat(clip_chunks, dim=0)
  frame_all = torch.cat(frame_chunks, dim=0)
  pass_all = torch.cat(pass_chunks, dim=0)

  stats = compute_manifold_stats(z_all, cmd_all, dz_chunks)

  out_path = Path(args.out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    "format": "supermimic_hlc_ref_v1",
    "base_actor_path": str(actor_path),
    "base_actor_sha256": base_sha,
    "motion_file": args.motion_file,
    "num_clips": num_clips,
    "clip_names": clip_names,
    "num_passes": args.num_passes,
    "perturb_std": args.perturb_std,
    "window_frames": args.window_frames,
    "cmd_window_mode": args.cmd_window_mode,
    "rep_state": rep_all,       # [N, 68] float32
    "cmd": cmd_all,             # [N, 3]  float32
    "z_motion": z_all,          # [N, 32] float32
    "clip_id": clip_all,        # [N]     int16
    "frame_in_clip": frame_all, # [N]     int32
    "pass_id": pass_all,        # [N]     int8
    "stats": stats,
  }
  torch.save(payload, out_path)

  # 同时写一份可读 JSON 流形体检报告，便于本地直接检查
  report = {
    "out_path": str(out_path),
    "elapsed_s": round(time.time() - t0, 2),
    "num_samples": stats["num_samples"],
    "num_clips": num_clips,
    "dropped_falls": dropped_falls,
    "cmd_window_mode": args.cmd_window_mode,
    "cmd_min": [round(v, 4) for v in stats["cmd_min"].tolist()],
    "cmd_max": [round(v, 4) for v in stats["cmd_max"].tolist()],
    "cmd_mean": [round(v, 4) for v in stats["cmd_mean"].tolist()],
    "cmd_std": [round(v, 4) for v in stats["cmd_std"].tolist()],
    "z_std_min_max": [round(float(stats["z_std"].min()), 4), round(float(stats["z_std"].max()), 4)],
    "pca_eff_dim_90": stats["pca_eff_dim_90"],
    "pca_eff_dim_95": stats["pca_eff_dim_95"],
    "dz_l2_mean": round(stats["dz_l2_mean"], 4),
    "dz_l2_p95": round(stats["dz_l2_p95"], 4),
    "dz_per_dim_rms": round(stats["dz_per_dim_rms"], 4),
    "velocity_buckets": {k: round(v, 4) for k, v in stats["velocity_buckets"].items()},
  }
  report_path = out_path.with_suffix(".stats.json")
  report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
  print("[hlc_collect] 流形体检摘要:", json.dumps(report, indent=2, ensure_ascii=False), flush=True)
  print(f"[hlc_collect] 已保存配对库 -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

  if args.flush_sleep > 0:
    print(f"[hlc_collect] 等待 {args.flush_sleep:.0f}s 供云端上传队列排空...", flush=True)
    time.sleep(args.flush_sleep)
  return 0


if __name__ == "__main__":
  sys.exit(main())
