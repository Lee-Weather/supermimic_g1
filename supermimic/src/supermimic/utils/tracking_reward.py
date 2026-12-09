"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit
penalties; body pos/ori targets are re-anchored
to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses``.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul, yaw_quat

from supermimic.utils.helpers import rotation_error_magnitude, small_matmul


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  pred_root_pos: torch.Tensor,
  pred_root_quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Re-anchor target body poses to predicted root xy + yaw.

  Target bodies are expressed in a frame whose xy + yaw come from the
  predicted root and whose z + roll/pitch come from the target root.
  """
  anchor_pos = target_pos[..., 0:1, :]

  delta_pos = torch.cat([pred_root_pos[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  delta_mat = matrix_from_quat(
    yaw_quat(quat_mul(pred_root_quat, quat_inv(target_quat[..., 0, :])))
  ).unsqueeze(-3)

  rel_pos = target_pos - anchor_pos
  tgt_pos = (
    delta_pos.unsqueeze(-2) + small_matmul(delta_mat, rel_pos.unsqueeze(-1))[..., 0]
  )
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat


def _f1_hardware_constraint_penalty(
  joint_pos: torch.Tensor,
  indices: tuple[int, int, int, int, int, int],
) -> torch.Tensor:
  """计算 F1 并联脚踝耦合包络与腰部安全区的可微软边界惩罚。

  indices 依次为 (left_ankle_pitch, left_ankle_roll, right_ankle_pitch,
  right_ankle_roll, lumbar_roll, lumbar_pitch)。
  """
  i_lap, i_lar, i_rap, i_rar, i_lr, i_lp = indices

  # 并联脚踝耦合包络（对齐 ankle_f1.yaml，内缩 0.02 rad 留出缓冲余量）
  def _ankle_violation(pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    abs_r = roll.abs()
    e_roll = (abs_r - 0.22).clamp(min=0.0)
    p_lo = (-0.48 + 0.60 * abs_r).clamp(min=-0.38)
    p_hi = (0.54 - 0.70 * abs_r).clamp(max=0.42)
    e_pitch = (p_lo - pitch).clamp(min=0.0) + (pitch - p_hi).clamp(min=0.0)
    e = e_roll + e_pitch
    return e + 2.0 * e * e

  ankle_pen = _ankle_violation(joint_pos[..., i_lap], joint_pos[..., i_lar]) + (
    _ankle_violation(joint_pos[..., i_rap], joint_pos[..., i_rar])
  )

  # 腰部安全区软边界：lumbar_roll 目标区 ±0.25（0.20 起罚），lumbar_pitch 下界 -0.16（-0.13 起罚）
  q_lr = joint_pos[..., i_lr]
  q_lp = joint_pos[..., i_lp]
  e_lr = (q_lr.abs() - 0.20).clamp(min=0.0)
  e_lp = (-0.13 - q_lp).clamp(min=0.0) + (q_lp - 0.55).clamp(min=0.0)
  e_lumbar = e_lr + e_lp
  lumbar_pen = e_lumbar + 2.0 * e_lumbar * e_lumbar

  return 5.0 * ankle_pen + 5.0 * lumbar_pen


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  f1_constraint_indices: tuple[int, int, int, int, int, int] | None = None,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to.
  """
  tgt_pos, tgt_mat = _reanchor_targets(
    target_pos, target_quat, aux_state[..., :3], aux_state[..., 3:7]
  )

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      0.5,
      0.4,
    ),
    (torch.sum((pred_pos - tgt_pos) ** 2, dim=-1).mean(-1), 1.0, 0.3),
    ((rotation_error_magnitude(pred_rot_mat, tgt_mat) ** 2).mean(-1), 1.0, 0.4),
    (torch.sum((pred_lin_vel - target_lin_vel) ** 2, dim=-1).mean(-1), 1.0, 1.0),
    (torch.sum((pred_ang_vel - target_ang_vel) ** 2, dim=-1).mean(-1), 1.0, 3.14),
  ]
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  total = reward - 0.1 * action_rate - 2.0 * joint_limit

  if f1_constraint_indices is not None:
    total = total - _f1_hardware_constraint_penalty(joint_pos, f1_constraint_indices)
    # 参考动作静止站立帧（水平线速度 < 0.05 m/s 且偏航角速度 < 0.1 rad/s）抑制根部水平漂移
    ref_xy_sq = torch.sum(target_lin_vel[..., 0, :2] ** 2, dim=-1)
    ref_wz_abs = target_ang_vel[..., 0, 2].abs()
    stand_mask = ((ref_xy_sq < 0.05**2) & (ref_wz_abs < 0.10)).to(total.dtype)
    pred_xy_sq = torch.sum(pred_lin_vel[..., 0, :2] ** 2, dim=-1)
    total = total - 0.5 * stand_mask * pred_xy_sq

  return dt * total
