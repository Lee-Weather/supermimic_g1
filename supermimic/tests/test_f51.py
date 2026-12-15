"""exp_sm_f1_5.1（R51 高腾空跑步单版本）本机 CPU 单元测试。

覆盖：
  1. 真实数据集 datasets/walk_run_v0.1 上五档重配分层、1000 bin 全覆盖及高腾空 2x 先验乘子；
  2. weights() 叠加 bin_prior 后仍精确维持 [0.08, 0.22, 0.10, 0.45, 0.15] 组间占比；
  3. 可微双脚腾空对齐项 airborne、0.055 m 跑速净空及双脚 z / 骨盆 z 梯度流；
  4. 移动段过度弯腰软护栏（|lumbar_pitch|>0.28 / |lumbar_roll|>0.20）及归中梯度；
  5. 松绑速度自适应负载 L（走 0.72x / 跑 0.90x，总权重 0.5）；
  6. 轻压 80k 课程（全程 75% 标称、弱腿 >= 0.78）与 configure 互斥校验；
  7. 队列脚本数据集与 manifest 核验、SL46-40k 前缀核验及 50/50 配比校验。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.f51 import (
  F1_RUN_NOISE,
  F1_RUN_X_RANGE,
  HIGH_FLIGHT_BOOST,
  PROPORTIONS_51,
  Run51,
  build_high_flight_bin_prior,
  configure,
  phase_labels_51,
)

REPO = Path(__file__).resolve().parents[2]


def test_51_phase_labels_and_high_flight_prior_on_real_dataset():
  """在真实 datasets/walk_run_v0.1/packed 上验证 5.1 五档分层与高腾空 2x 先验乘子。"""
  packed = REPO / "datasets/walk_run_v0.1/packed"
  if not (packed / "motion_ends.npy").exists():
    pytest.skip("datasets/walk_run_v0.1/packed 不存在")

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
  _, gate, group, _, run_blend = phase_labels_51(cmd, ends)

  assert len(group) == 87480
  # 中速 0.65 <= vx < 1.25 全部归入组 1（起停与中速衔接）
  mid_mask = (cmd[:, 0] >= 0.65) & (cmd[:, 0] < 1.25)
  assert (group[mid_mask] == 1).all()

  bins = 1000
  mid = ((torch.arange(bins) + 0.5) * (len(group) - 2) / bins).long()
  bin_labels = group[mid]
  counts = torch.bincount(bin_labels, minlength=5)
  assert (counts > 0).all(), f"存在空分组 bin: {counts.tolist()}"

  prior, boosted = build_high_flight_bin_prior(packed, names, ends, mid, bin_labels)
  assert boosted > 0, "未在直线巡航跑分组中命中任何高腾空片段"
  # 非组 3 必须严格为 1.0
  assert (prior[bin_labels != 3] == 1.0).all()
  assert torch.isclose(prior[prior > 1.0], torch.tensor(HIGH_FLIGHT_BOOST)).all()
  assert (run_blend[cmd[:, 0] <= 1.05] == 0.0).all()
  assert (run_blend[cmd[:, 0] >= 1.30] == 1.0).all()
  assert float(gate[ends[-62] - 1]) == 1.0


def test_51_stratum_weights_with_high_flight_prior():
  """验证高腾空 2x 先验乘子与五档配比 [0.08, 0.22, 0.10, 0.45, 0.15] 同时精确成立。"""
  obj = Run51.__new__(Run51)
  obj.bin_labels = torch.tensor([0, 1, 2, 3, 3, 4])
  obj.onehot = torch.nn.functional.one_hot(obj.bin_labels, 5).float()
  obj.proportions = torch.tensor(PROPORTIONS_51)
  obj.bin_prior = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0, 1.0])
  w = obj.weights(torch.ones(6))
  torch.testing.assert_close(w @ obj.onehot, obj.proportions)
  # 组 3 内两个等概率 bin，高腾空 bin 应恰好是普通 bin 的 2 倍
  assert torch.isclose(w[4], 2.0 * w[3])


def test_51_airborne_penalty_waist_guard_and_relaxed_load():
  """验证可微双脚腾空对齐项、移动弯腰护栏、0.72x/0.90x(0.5x) 松绑负载及反向梯度。"""
  obj = Run51.__new__(Run51)
  obj.legs = torch.arange(8)
  obj.waist, obj.waist_roll = 8, 9
  obj.pelvis, obj.feet, obj.torso = 0, [1, 2], 3
  obj.gate = torch.tensor([0.0, 0.0])
  obj.forward = torch.tensor([True, True])
  obj.run_blend = torch.tensor([0.0, 1.0])  # 帧 0=走速，帧 1=跑速
  obj.kcol, obj.dcol = torch.arange(8), torch.arange(8, 16)
  obj.kp, obj.kd, obj.limit = 100.0, 5.0, 130.0
  obj.bounds = torch.tensor([[-2.0, 2.0]] * 8)
  obj.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.ones(16))
  obj.dyn = SimpleNamespace(proc=lambda x: x)
  obj.stand, obj.load = 1.0, 0.5
  obj.walk_load_thresh, obj.run_load_thresh = 0.72, 0.90

  # 1. 松绑负载验证：施加 110 N·m（> 93.6 走阈值，但 < 117.0 跑阈值）
  pos = torch.zeros(2, 4, 3)
  pos[:, 0, 2] = 0.62
  pos[:, 1:3, 2] = 0.12  # 实际双脚净空 0.086 m，令 gait=0 且 airborne=0
  ref_pos = pos.clone()
  vel = torch.zeros_like(pos)
  rot = torch.eye(3).expand(2, 4, 3, 3).clone()
  rot[:, 3] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
  state = torch.zeros(2, 58)
  action = torch.zeros(2, 29)
  action[0, 7] = 1.10  # tau = 110 N·m
  action[1, 7] = 1.10  # tau = 110 N·m < 117.0 N·m
  p_110, _ = obj.penalty(
    torch.arange(2), (pos, rot, vel, None), (ref_pos, None, vel, None),
    state, state, action, torch.zeros(2, 16),
  )
  assert p_110[0].item() > 0.3
  assert p_110[1].item() == 0.0

  # 2. 双脚腾空对齐项 airborne + 移动段弯腰护栏 + 125 N·m 跑速超限梯度
  pos_b = pos.clone()
  pos_b[1, 0, 2] = 0.58  # 骨盆低于参考 0.64 m
  pos_b[1, 1:3, 2] = 0.044  # clearance = 0.010 m，低于参考 ref_both_z = 0.056 m
  pos_b.requires_grad_()
  ref_pos_b = pos.clone()
  ref_pos_b[1, 0, 2] = 0.64
  ref_pos_b[1, 1:3, 2] = 0.090  # ref_both_z = 0.056 m > 0.018 m -> 触发 airborne
  after_b = state.clone()
  after_b[1, 8] = 0.40  # |lumbar_pitch| = 0.40 > 0.28 -> 触发弯腰护栏
  after_b.requires_grad_()
  action_b = action.clone()
  action_b[1, 7] = 1.25  # tau = 125 N·m > 117.0 N·m
  action_b.requires_grad_()

  p_b, _ = obj.penalty(
    torch.arange(2), (pos_b, rot, vel, None), (ref_pos_b, None, vel, None),
    state, after_b, action_b, torch.zeros(2, 16),
  )
  assert p_b[1].item() > 0.2
  p_b[1].backward()
  # airborne 应给骨盆 z 与低脚 z 施加负梯度（推动抬高）
  assert pos_b.grad[1, 0, 2] < 0
  assert pos_b.grad[1, 1, 2] < 0 or pos_b.grad[1, 2, 2] < 0
  # 弯腰护栏应给正弯腰施加正梯度（拉回直立）
  assert after_b.grad[1, 8] > 0
  # 负载惩罚应给 125 N·m 施加正梯度（压低超限力矩）
  assert action_b.grad[1, 7] > 0


def test_51_light_curriculum_and_configure_exclusion():
  """验证 5.1 轻压课程（全程 75% 标称、弱腿 >= 0.78）与 configure 互斥校验。"""
  from supermimic.tasks.task_spec import TasksCfg

  obj = Run51.__new__(Run51)
  obj.smoke = False
  obj.stage = -1
  obj.spec = SimpleNamespace(raw=torch.zeros(4, 3))
  for step, expected_min_leg in ((0, 1.0), (2500, 0.90), (20000, 0.84), (40000, 0.78), (55000, 0.78)):
    obj.curriculum(step)
    assert obj.nominal_prob == 0.75
    assert abs(float(obj.leg_levels.min().item()) - expected_min_leg) < 1e-6
    assert float(obj.waist_levels.min().item()) >= 0.85 - 1e-6

  args = SimpleNamespace(
    env=SimpleNamespace(seed=0, events={}),
    runner=SimpleNamespace(
      f45_group="",
      f46_group="",
      f50_group="",
      f51_group="R51",
      f51_parent="/tmp/parent",
      f51_seed=17,
      wandb_run_path=None,
      sampling_mode="return",
      tasks=TasksCfg(),
    ),
  )
  configure(args)
  assert args.env.seed == 17
  assert "f51" in args.env.events
  assert args.runner.tasks.velocity.lin_vel_x_range == F1_RUN_X_RANGE
  assert args.runner.tasks.velocity.command_noise == F1_RUN_NOISE

  args.runner.f50_group = "R5_base"
  with pytest.raises(ValueError, match="不能与"):
    configure(args)


def test_51_queue_verification_and_50_50_mix(tmp_path):
  """验证 5.1 队列脚本数据集+manifest 校验、SL46-40k 前缀核验及保持 50/50 配比。"""
  queue_path = REPO / "tools/train_f1_51_queue.py"
  src = queue_path.read_text(encoding="utf-8")
  assert 'SM_MIX_MOTION="0.5"' in src
  assert 'SM_MIX_VELOCITY="0.5"' in src

  spec = importlib.util.spec_from_file_location("train_f1_51_queue", queue_path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  assert mod.DEFAULT_GROUPS == ("R51",)

  ds = REPO / "datasets/walk_run_v0.1/packed"
  if (ds / "motion_ends.npy").exists():
    assert mod.verify_dataset(ds) == ds

  local_actor = REPO / "models/f1_46_SL46_s17_50k_20261214/actor_0040000.pt"
  if local_actor.exists():
    (tmp_path / "actor_0040000.pt").write_bytes(local_actor.read_bytes())
    (tmp_path / "world_model_0040000.pt").write_bytes(b"placeholder")
    mod.verify_parent(tmp_path, 40000)
