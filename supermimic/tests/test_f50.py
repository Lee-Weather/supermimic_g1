"""exp_sm_f1_5（走跑一体 0->2.3 m/s）本机 CPU 单元测试。

覆盖：
  1. 真实数据集 datasets/walk_run_v0.1 五档语义分层与 1000 bin 全覆盖；
  2. 五档配比 [0.10, 0.15, 0.25, 0.35, 0.15] 归一化与组内权重保持；
  3. 速度自适应负载阈值（走 0.68x / 跑 0.78x 或 0.74x）、腾空双脚 gait 净空与反向梯度；
  4. 80k 分阶段余弦 LR 表、冒烟压缩、渐进课程标称比例与原地 LR 更新；
  5. 同构 104D 世界模型与指定步数 parent_step=40000 父模型无损加载；
  6. configure 互斥校验与 f1_run 速度范围注入；
  7. 队列脚本数据集校验与本地 SL46-40k 权重 SHA256 前缀核验。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from supermimic.f50 import (
  F1_RUN_NOISE,
  F1_RUN_X_RANGE,
  LR_SCHEDULE,
  Run50,
  actor_lr_for,
  configure,
  load_actor,
  load_world,
  phase_labels_50,
)
from supermimic.learners.policy_learner import BpttPolicyLearner

REPO = Path(__file__).resolve().parents[2]


def test_50_phase_labels_on_real_walk_run_dataset():
  """在真实 datasets/walk_run_v0.1/packed 上验证五档分层、1000 bin 全覆盖及 run_blend。"""
  packed = REPO / "datasets/walk_run_v0.1/packed"
  if not (packed / "motion_ends.npy").exists():
    pytest.skip("datasets/walk_run_v0.1/packed 不存在")

  ends_np = np.load(packed / "motion_ends.npy")
  q = np.load(packed / "root_quat_w.npy")
  lv = np.load(packed / "root_lin_vel_w.npy")
  av = np.load(packed / "root_ang_vel_w.npy")

  # 世界系 -> 机体系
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
  still, gate, group, forward, run_blend = phase_labels_50(cmd, ends)

  assert len(group) == 87480
  bins = 1000
  mid = ((torch.arange(bins) + 0.5) * (len(group) - 2) / bins).long()
  counts = torch.bincount(group[mid], minlength=5)
  assert (counts > 0).all(), f"存在空分组 bin: {counts.tolist()}"
  # 校验 run_blend 在低速为 0、高速 >= 1.30 为 1
  assert (run_blend[cmd[:, 0] <= 1.05] == 0.0).all()
  assert (run_blend[cmd[:, 0] >= 1.30] == 1.0).all()
  # 静止保持片段末尾 gate 必为 1.0
  assert float(gate[ends[-62] - 1]) == 1.0


def test_50_five_tier_stratum_weights():
  """验证五档分层配比精确归一化至 [0.10, 0.15, 0.25, 0.35, 0.15]。"""
  obj = Run50.__new__(Run50)
  obj.bin_labels = torch.tensor([0, 0, 1, 2, 2, 3, 3, 4])
  obj.onehot = torch.nn.functional.one_hot(obj.bin_labels, 5).float()
  obj.proportions = torch.tensor([0.10, 0.15, 0.25, 0.35, 0.15])
  w = obj.weights(torch.tensor([1.0, 3.0, 2.0, 4.0, 2.0, 1.0, 2.0, 5.0]))
  torch.testing.assert_close(w @ obj.onehot, obj.proportions)
  assert torch.isclose(w[1], 3.0 * w[0])
  assert torch.isclose(w[6], 2.0 * w[5])


def test_50_speed_adaptive_load_and_flight_gait_and_gradients():
  """验证速度自适应 L（走 0.68x / 跑 0.78x vs 0.74x）、双脚腾空净空与梯度流。"""
  obj = Run50.__new__(Run50)
  obj.legs = torch.arange(8)
  obj.waist, obj.waist_roll = 8, 9
  obj.feet, obj.torso = [1, 2], 3
  obj.gate = torch.tensor([0.0, 0.0])
  obj.forward = torch.tensor([True, True])
  obj.run_blend = torch.tensor([0.0, 1.0])  # 帧 0=走速，帧 1=跑速
  obj.kcol, obj.dcol = torch.arange(8), torch.arange(8, 16)
  obj.kp, obj.kd, obj.limit = 100.0, 5.0, 130.0
  obj.bounds = torch.tensor([[-2.0, 2.0]] * 8)
  obj.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.ones(16))
  obj.dyn = SimpleNamespace(proc=lambda x: x)
  obj.stand, obj.load = 1.0, 1.0
  obj.walk_load_thresh = 0.68

  # 场景 A：两帧都施加 95.0 N·m（> 88.4 N·m 走阈值，但 < 101.4 N·m R5_base 跑阈值）
  pos = torch.zeros(2, 4, 3)
  pos[:, :, 2] = 0.08  # 高于净空目标，令 gait=0 以隔离检验 L
  ref_pos = pos.clone()
  vel = torch.zeros_like(pos)
  rot = torch.eye(3).expand(2, 4, 3, 3).clone()
  rot[:, 3] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
  state = torch.zeros(2, 58)
  state[1, 29 + 7] = 10.0  # 帧 1 第 7 轴角速度 10 rad/s
  action = torch.zeros(2, 29)
  action[0, 7] = 0.95  # tau = 100 * 0.95 = 95.0 N·m
  action[1, 7] = 1.45  # tau = 100 * 1.45 - 5 * 10 = 95.0 N·m

  obj.run_load_thresh, obj.run_dq_weight = 0.78, 0.0
  p_base_95, _ = obj.penalty(
    torch.arange(2), (pos, rot, vel, None), (ref_pos, None, vel, None),
    state, state, action, torch.zeros(2, 16),
  )
  # 走速帧 95 N·m > 88.4 N·m 必受罚；R5_base 跑速帧 95 N·m < 101.4 N·m 必零罚
  assert p_base_95[0].item() > 0.3
  assert p_base_95[1].item() == 0.0

  # 场景 B：帧 1（跑速）施加 108 N·m 且双脚参考同时腾空 (ref_z=0.08) 但实际高度偏低 (0.05 -> clearance=0.016 < 0.040)
  pos_b = pos.clone()
  pos_b[1, 1:3, 2] = 0.05  # base = 0.05 - 0.034 = 0.016 < 0.040
  pos_b.requires_grad_()
  ref_pos_b = pos.clone()
  ref_pos_b[1, 1:3, 2] = 0.08  # 双脚同时腾空，rel_lifted==0 但 flight_lifted==True
  vel_b = torch.zeros_like(pos)
  vel_b[1, 1:3, 0] = 1.6  # ref_v = 2.56 > 0.25
  action_b = action.clone()
  action_b[1, 7] = 1.58  # tau = 158 - 50 = 108 N·m > 101.4 & 96.2
  action_b.requires_grad_()

  obj.run_load_thresh, obj.run_dq_weight = 0.78, 0.0
  p_base_108, _ = obj.penalty(
    torch.arange(2), (pos_b, rot, vel_b, None), (ref_pos_b, None, vel_b, None),
    state, state, action_b, torch.zeros(2, 16),
  )
  obj.run_load_thresh, obj.run_dq_weight = 0.74, 0.002
  p_safe_108, _ = obj.penalty(
    torch.arange(2), (pos_b, rot, vel_b, None), (ref_pos_b, None, vel_b, None),
    state, state, action_b, torch.zeros(2, 16),
  )
  assert p_safe_108[1].item() > p_base_108[1].item()

  p_safe_108.sum().backward()
  assert action_b.grad[1, 7] > 0  # 压低超限力矩
  # 双脚同时腾空且净空不足 0.040 m，双脚 z 均应获得负梯度（推动抬高双脚）
  assert pos_b.grad[1, 1, 2] < 0 and pos_b.grad[1, 2, 2] < 0


def test_50_lr_schedule_and_curriculum_progression():
  """验证 80k 余弦 LR 表、冒烟压缩、课程 nominal_prob 演化及原地更新。"""
  assert actor_lr_for(0) == LR_SCHEDULE[0][1] == 5e-5
  assert actor_lr_for(24999) == 5e-5
  assert actor_lr_for(25000) == 3e-5
  assert actor_lr_for(45000) == 2e-5
  assert actor_lr_for(65000) == 8e-6
  assert actor_lr_for(170, smoke=True) == 8e-6

  obj = Run50.__new__(Run50)
  obj.smoke = False
  obj.stage = -1
  obj.spec = SimpleNamespace(raw=torch.zeros(4, 3))
  expected = [(0, 0, 0.70), (2500, 1, 0.70), (20000, 2, 0.60), (35000, 3, 0.50), (50000, 4, 0.50)]
  for step, stg, nom_p in expected:
    obj.curriculum(step)
    assert obj.stage == stg and obj.nominal_prob == nom_p

  # 原地更新张量 LR，不破坏 _captured_update
  net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
  learner = BpttPolicyLearner.__new__(BpttPolicyLearner)
  lr_t = torch.tensor(5e-5)
  ptr = lr_t.data_ptr()
  learner.actor_optimizers = [torch.optim.Adam(net.parameters(), lr=lr_t)]
  sentinel = object()
  learner._captured_update = sentinel
  obj.current_lr = 5e-5
  obj.maybe_update_lr(45000, learner)
  assert obj.current_lr == 2e-5
  assert learner._captured_update is sentinel
  assert learner.actor_optimizers[0].param_groups[0]["lr"].data_ptr() == ptr
  assert abs(float(learner.actor_optimizers[0].param_groups[0]["lr"].item()) - 2e-5) < 1e-12


def test_50_isomorphic_104d_world_and_actor_step_loading(tmp_path):
  """验证 104D 同构世界模型与指定 step=40000 父模型无损加载与维度失配拦截。"""
  w_mat = torch.randn(32, 201)
  b_vec = torch.randn(32)
  mean_104 = torch.randn(104)
  scale_104 = torch.ones(104)
  torch.save(
    {
      "sim_context": {"mean": mean_104, "scale": scale_104},
      "dynamics": {
        "action_scale": torch.ones(29),
        "action_offset": torch.zeros(29),
        "mlp.0.weight": w_mat,
        "mlp.0.bias": b_vec,
      },
    },
    tmp_path / "world_model_0040000.pt",
  )

  class DummyDyn(nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer("action_scale", torch.ones(29))
      self.register_buffer("action_offset", torch.zeros(29))
      self.mlp = nn.Sequential(nn.Linear(201, 32))

  class DummyCtx(nn.Module):
    def __init__(self, dim: int):
      super().__init__()
      self.register_buffer("mean", mean_104[:dim].clone())
      self.register_buffer("scale", scale_104[:dim].clone())

  wm_ok = SimpleNamespace(sim_context=DummyCtx(104), dynamics=DummyDyn())
  load_world(wm_ok, tmp_path, parent_step=40000)
  torch.testing.assert_close(wm_ok.dynamics.mlp[0].weight, w_mat, atol=0, rtol=0)

  wm_bad = SimpleNamespace(sim_context=DummyCtx(101), dynamics=DummyDyn())
  with pytest.raises(ValueError, match="同构"):
    load_world(wm_bad, tmp_path, parent_step=40000)

  actor_src = nn.Linear(8, 4)
  torch.save(actor_src.state_dict(), tmp_path / "actor_0040000.pt")
  actor_dst = nn.Linear(8, 4)
  load_actor(actor_dst, tmp_path, parent_step=40000)
  torch.testing.assert_close(actor_dst.weight, actor_src.weight, atol=0, rtol=0)


def test_50_configure_and_mutual_exclusion():
  """验证 configure 注入 f1_run 速度范围并与 f45/f46 互斥。"""
  from supermimic.tasks.task_spec import TasksCfg

  args = SimpleNamespace(
    env=SimpleNamespace(seed=0, events={}),
    runner=SimpleNamespace(
      f45_group="",
      f46_group="",
      f50_group="R5_base",
      f50_parent="/tmp/parent",
      f50_seed=17,
      wandb_run_path=None,
      sampling_mode="return",
      tasks=TasksCfg(),
    ),
  )
  configure(args)
  assert args.env.seed == 17
  assert "f50" in args.env.events
  assert args.runner.tasks.velocity.lin_vel_x_range == F1_RUN_X_RANGE
  assert args.runner.tasks.velocity.command_noise == F1_RUN_NOISE

  args.runner.f46_group = "SL46"
  with pytest.raises(ValueError, match="不能与"):
    configure(args)


def test_50_queue_dataset_and_parent_verification(tmp_path):
  """验证队列脚本核验真实数据集 walk_run_v0.1 及本地 SL46-40k 权重前缀。"""
  spec = importlib.util.spec_from_file_location("train_f1_50_queue", REPO / "tools/train_f1_50_queue.py")
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)

  ds = REPO / "datasets/walk_run_v0.1/packed"
  if (ds / "motion_ends.npy").exists():
    assert mod.verify_dataset(ds) == ds

  # 用本地已拉回校验的 SL46-40k actor + 占位 world_model 验证前缀核验逻辑
  local_actor = REPO / "models/f1_46_SL46_s17_50k_20261214/actor_0040000.pt"
  if local_actor.exists():
    (tmp_path / "actor_0040000.pt").write_bytes(local_actor.read_bytes())
    (tmp_path / "world_model_0040000.pt").write_bytes(b"placeholder")
    mod.verify_parent(tmp_path, 40000)
