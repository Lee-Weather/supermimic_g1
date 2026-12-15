"""exp_sm_f1_5.2（R52 高腾空直跑高速专精）本机 CPU 单元测试。

覆盖：
  1. 真实镜像数据集 datasets/walk_run_v0.2 五档分层、|wz|<=0.12 纯直线约束、高腾空 2x 与高速 1.5x 先验；
  2. weights() 叠加双先验后严格维持 [0.05, 0.20, 0.05, 0.50, 0.20] 组间占比；
  3. 8x 放大 airborne 腾空驱动、直行锁直 straight_yaw、脚踝安全域 ankle_guard、腰护栏及反向梯度；
  4. 80k 两段式课程（80% -> 70% 标称、弱腿至 0.70）与 configure 低 wz 噪声 + 互斥校验；
  5. 队列脚本核验 walk_run_v0.2（229 条 / 101,926 帧）、SL46-40k 前缀及 50/50 配比。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.f52 import (
  F1_RUN_NOISE_52,
  F1_RUN_X_RANGE,
  PROPORTIONS_52,
  Run52,
  STRAIGHT_WZ_MAX,
  build_run_bin_prior_52,
  configure,
  phase_labels_52,
)

REPO = Path(__file__).resolve().parents[2]


def test_52_phase_labels_and_dual_prior_on_real_mirrored_dataset():
  """在真实镜像集 datasets/walk_run_v0.2/packed 上验证五档分层与双先验乘子。"""
  packed = REPO / "datasets/walk_run_v0.2/packed"
  if not (packed / "motion_ends.npy").exists():
    pytest.skip("datasets/walk_run_v0.2/packed 不存在")

  ends_np = np.load(packed / "motion_ends.npy")
  names = json.loads((packed / "motion_names.json").read_text(encoding="utf-8"))
  q = np.load(packed / "root_quat_w.npy")
  lv = np.load(packed / "root_lin_vel_w.npy")
  av = np.load(packed / "root_ang_vel_w.npy")

  w, u = q[:, 0:1], -q[:, 1:4]
  vb = lv + w * (2.0 * np.cross(u, lv)) + np.cross(u, 2.0 * np.cross(u, lv))
  wb = av + w * (2.0 * np.cross(u, av)) + np.cross(u, 2.0 * np.cross(u, av))

  starts = np.concatenate([[0], ends_np[:-1]])
  cmd_np = np.empty((len(vb), 3), dtype=np.float32)
  for s, e in zip(starts, ends_np):
    n = int(e - s)
    idx = np.arange(n)
    lo = np.maximum(0, idx - 7)
    hi = np.minimum(n, idx + 8)
    for col, arr in enumerate((vb[s:e, 0], vb[s:e, 1], wb[s:e, 2])):
      csum = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
      cmd_np[s:e, col] = (csum[hi] - csum[lo]) / (hi - lo)

  cmd = torch.from_numpy(cmd_np)
  ends = torch.from_numpy(ends_np.astype(np.int64))
  _, gate, group, _, run_blend, straight_run = phase_labels_52(cmd, ends)

  assert len(group) == 101926
  # Group 3 必须严格不含 |wz| > 0.12 的弧线污染
  assert (cmd[group == 3, 2].abs() <= STRAIGHT_WZ_MAX + 1e-6).all()
  assert straight_run.any()
  assert (cmd[straight_run, 2].abs() < STRAIGHT_WZ_MAX).all()

  bins = 1000
  mid = ((torch.arange(bins) + 0.5) * (len(group) - 2) / bins).long()
  bl = group[mid]
  counts = torch.bincount(bl, minlength=5)
  assert (counts > 0).all(), f"存在空分组 bin: {counts.tolist()}"

  prior, n_flt, n_spd = build_run_bin_prior_52(packed, names, ends, mid, bl, cmd[mid, 0])
  assert n_flt > 0 and n_spd > 0
  assert (prior[bl != 3] == 1.0).all()
  assert (run_blend[cmd[:, 0] <= 1.05] == 0.0).all()
  assert (run_blend[cmd[:, 0] >= 1.30] == 1.0).all()
  assert float(gate[ends[106] - 1]) == 1.0  # hold46 末帧


def test_52_stratum_weights_with_dual_prior():
  """验证高腾空 2x + 高速 1.5x 叠乘先验与五档配比 [0.05, 0.20, 0.05, 0.45, 0.25] 同时成立。"""
  obj = Run52.__new__(Run52)
  obj.bin_labels = torch.tensor([0, 1, 2, 3, 3, 3, 3, 4])
  obj.onehot = torch.nn.functional.one_hot(obj.bin_labels, 5).float()
  obj.proportions = torch.tensor(PROPORTIONS_52)
  obj.bin_prior = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 3.0, 1.0])
  w = obj.weights(torch.ones(8))
  torch.testing.assert_close(w @ obj.onehot, obj.proportions)
  assert torch.isclose(w[4], 1.5 * w[3])
  assert torch.isclose(w[5], 2.0 * w[3])
  assert torch.isclose(w[6], 3.0 * w[3])


def test_52_penalties_airborne_straight_yaw_ankle_guard_and_gradients():
  """验证 8x 腾空、直行锁直、脚踝安全域护栏、腰护栏与松绑负载及全部反向梯度。"""
  obj = Run52.__new__(Run52)
  obj.legs = torch.arange(8)
  obj.waist_yaw, obj.waist_roll, obj.waist = 8, 9, 10
  obj.ankle_p = torch.tensor([11, 13])
  obj.ankle_r = torch.tensor([12, 14])
  obj.pelvis, obj.feet, obj.torso = 0, [1, 2], 3
  obj.gate = torch.tensor([0.0, 0.0])
  obj.forward = torch.tensor([True, True])
  obj.run_blend = torch.tensor([0.0, 1.0])
  obj.straight_run = torch.tensor([False, True])
  obj.ref_vy = torch.tensor([0.0, 0.0])
  obj.kcol, obj.dcol = torch.arange(8), torch.arange(8, 16)
  obj.kp, obj.kd, obj.limit = 100.0, 5.0, 130.0
  obj.bounds = torch.tensor([[-2.0, 2.0]] * 8)
  obj.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.ones(16))
  obj.dyn = SimpleNamespace(proc=lambda x: x)
  obj.stand, obj.load = 1.0, 0.5
  obj.walk_load_thresh, obj.run_load_thresh = 0.72, 0.90

  pos = torch.zeros(2, 4, 3)
  pos[:, 0, 2] = 0.58
  pos[:, 1:3, 2] = 0.044  # clearance = 0.010 m
  pos.requires_grad_()
  ref_pos = torch.zeros(2, 4, 3)
  ref_pos[:, 0, 2] = 0.64
  ref_pos[:, 1:3, 2] = 0.090  # ref_both_z = 0.056 m > 0.015 -> 触发 8x airborne

  rot = torch.eye(3).expand(2, 4, 3, 3).clone()
  rot[:, 3] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
  vel = torch.zeros(2, 4, 3)
  vel[1, 0, 1] = 0.25  # 帧 1 侧滑 vy = +0.25 m/s
  vel.requires_grad_()
  ang_vel = torch.zeros(2, 4, 3)
  ang_vel[1, 0, 2] = -0.20  # 帧 1 向右偏航 wz = -0.20 rad/s
  ang_vel.requires_grad_()
  ref_ang = torch.zeros(2, 4, 3)

  state = torch.zeros(2, 58)
  after = torch.zeros(2, 58)
  after[1, 8] = 0.15   # lumbar_yaw 拧腰
  after[1, 10] = 0.38  # lumbar_pitch > 0.26
  after[1, 11] = 0.45  # left_ankle_pitch > 0.36 -> 撞脚踝软墙
  after[1, 12] = 0.35  # left_ankle_roll > 0.28 -> 撞脚踝软墙
  after.requires_grad_()
  action = torch.zeros(2, 29)
  action[1, 7] = 1.25  # tau = 125 N·m > 117.0 N·m
  action.requires_grad_()

  p, _ = obj.penalty(
    torch.arange(2), (pos, rot, vel, ang_vel), (ref_pos, None, torch.zeros_like(vel), ref_ang),
    state, after, action, torch.zeros(2, 16),
  )
  assert p[1].item() > 0.8  # 8x airborne + straight_yaw + ankle_guard + waist_guard + L
  p[1].backward()
  # 1. airborne 推高骨盆 z 与脚底 z
  assert pos.grad[1, 0, 2] < 0 and (pos.grad[1, 1, 2] < 0 or pos.grad[1, 2, 2] < 0)
  # 2. straight_yaw 拉回右偏 wz (-0.20 -> grad < 0) 与正侧滑 vy (+0.25 -> grad > 0) 与拧腰 (+0.15 -> grad > 0)
  assert ang_vel.grad[1, 0, 2] < 0
  assert vel.grad[1, 0, 1] > 0
  assert after.grad[1, 8] > 0
  # 3. waist_guard 与 ankle_guard 产生正确归中梯度
  assert after.grad[1, 10] > 0
  assert after.grad[1, 11] > 0 and after.grad[1, 12] > 0
  # 4. 负载惩罚压低 125 N·m
  assert action.grad[1, 7] > 0


def test_52_two_phase_curriculum_and_configure_exclusion():
  """验证 5.2 两段式课程（80% -> 70% 标称，弱腿至 0.70）与低 wz 噪声配置及互斥校验。"""
  from supermimic.tasks.task_spec import TasksCfg

  obj = Run52.__new__(Run52)
  obj.smoke = False
  obj.stage = -1
  obj.spec = SimpleNamespace(raw=torch.zeros(4, 3))
  expected = [
    (0, 0.80, 1.00),
    (2500, 0.80, 0.90),
    (20000, 0.80, 0.84),
    (45000, 0.70, 0.76),
    (60000, 0.70, 0.70),
  ]
  for step, exp_nom, exp_leg in expected:
    obj.curriculum(step)
    assert obj.nominal_prob == exp_nom
    assert abs(float(obj.leg_levels.min().item()) - exp_leg) < 1e-6

  args = SimpleNamespace(
    env=SimpleNamespace(seed=0, events={}),
    runner=SimpleNamespace(
      f45_group="",
      f46_group="",
      f50_group="",
      f51_group="",
      f52_group="R52",
      f52_parent="/tmp/parent",
      f52_seed=17,
      wandb_run_path=None,
      sampling_mode="return",
      tasks=TasksCfg(),
    ),
  )
  configure(args)
  assert args.env.seed == 17
  assert "f52" in args.env.events
  assert args.runner.tasks.velocity.lin_vel_x_range == F1_RUN_X_RANGE
  assert args.runner.tasks.velocity.command_noise == F1_RUN_NOISE_52 == (0.08, 0.03, 0.05)

  args.runner.f51_group = "R51"
  with pytest.raises(ValueError, match="不能与"):
    configure(args)


def test_52_queue_verification_and_50_50_mix(tmp_path):
  """验证 5.2 队列脚本核验镜像数据集 walk_run_v0.2、SL46-40k 前缀及 50/50 配比。"""
  queue_path = REPO / "tools/train_f1_52_queue.py"
  src = queue_path.read_text(encoding="utf-8")
  assert 'SM_MIX_MOTION="0.5"' in src
  assert 'SM_MIX_VELOCITY="0.5"' in src

  spec = importlib.util.spec_from_file_location("train_f1_52_queue", queue_path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  assert mod.DEFAULT_GROUPS == ("R52",)

  ds = REPO / "datasets/walk_run_v0.2/packed"
  if (ds / "motion_ends.npy").exists():
    assert mod.verify_dataset(ds) == ds

  local_actor = REPO / "models/f1_46_SL46_s17_50k_20261214/actor_0040000.pt"
  if local_actor.exists():
    (tmp_path / "actor_0040000.pt").write_bytes(local_actor.read_bytes())
    (tmp_path / "world_model_0040000.pt").write_bytes(b"placeholder")
    mod.verify_parent(tmp_path, 40000)
