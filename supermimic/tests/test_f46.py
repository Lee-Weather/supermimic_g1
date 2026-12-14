"""exp_sm_f1_4.6 CPU 单元测试：覆盖采样配比、强化 S、新版混合 L、3 维扩维与 LR 调度。"""

from types import SimpleNamespace

import torch
import torch.nn as nn

from supermimic.f46 import LR_SCHEDULE, Walk46, actor_lr_for, load_world
from supermimic.learners.learner_utils import build_optimizers
from supermimic.learners.policy_learner import BpttPolicyLearner


def test_46_stratum_proportions_rebalanced():
  """验证 4.6 分层配比精确归一化到 [0.14, 0.18, 0.50, 0.18]。"""
  obj = Walk46.__new__(Walk46)
  obj.bin_labels = torch.tensor([0, 0, 1, 2, 2, 3, 3])
  obj.onehot = torch.nn.functional.one_hot(obj.bin_labels, 4).float()
  obj.proportions = torch.tensor([0.14, 0.18, 0.50, 0.18])
  w = obj.weights(torch.tensor([1.0, 3.0, 2.0, 4.0, 4.0, 1.0, 2.0]))
  torch.testing.assert_close(w @ obj.onehot, obj.proportions)
  assert torch.isclose(w[1], 3.0 * w[0])


def test_46_stand_and_hybrid_load_penalty_and_gradients():
  """验证强化 S（含侧倾/腰滚）与新版混合 L 在 100 N·m 处的解析值与量级显著提升。"""
  obj = Walk46.__new__(Walk46)
  obj.legs = torch.arange(8)
  obj.waist, obj.waist_roll = 8, 9
  obj.feet, obj.torso = [1, 2], 3
  obj.gate = torch.tensor([1.0, 0.0])
  obj.forward = torch.tensor([False, True])
  obj.kcol, obj.dcol = torch.arange(8), torch.arange(8, 16)
  obj.kp, obj.kd, obj.limit = 100.0, 5.0, 130.0
  obj.bounds = torch.tensor([[-2.0, 2.0]] * 8)
  obj.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.ones(16))
  obj.dyn = SimpleNamespace(proc=lambda x: x)

  pos = torch.zeros(2, 4, 3)
  pos[:, :, 2] = 0.034
  ref_pos = pos.clone()
  ref_pos[1, 1, 2] += 0.04
  pos.requires_grad_()
  vel = torch.zeros_like(pos)
  vel[1, 1, 0] = 0.8
  # 按真实 f1_29.xml lumbar_pitch_link 零位坐标系 (X=前, Y=上, Z=右) 构造躯干矩阵，
  # 验证直立时 pitch_lean==0、roll_lean==0，并施加 0.10 侧倾检验新项生效
  rot = torch.eye(3).expand(2, 4, 3, 3).clone()
  upright_torso = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
  rot[:, 3] = upright_torso
  rot[0, 3, 2, 2] = 0.10
  state = torch.zeros(2, 58)
  state[0, 9] = 0.12  # lumbar_roll_joint
  action = torch.zeros(2, 29)
  # 让第 7 轴在帧 0 产生 100.0 N·m 需求（100 * 1.0 = 100 N·m > 0.68*130 = 88.4 N·m）
  action[0, 7] = 1.0
  action.requires_grad_()

  args = (
    torch.arange(2),
    (pos, rot, vel, None),
    (ref_pos, None, vel, None),
    state,
    state,
    action,
    torch.zeros(2, 16),
  )

  obj.stand, obj.load = 1.0, 0.0
  p_s, st_s = obj.penalty(*args)
  obj.stand, obj.load = 1.0, 1.0
  p_sl, st_sl = obj.penalty(*args)

  # 校验 S 捕获侧倾与腰滚（0.8*0.1^2 + 0.8*0.12^2 = 0.01952），且直立帧不受局部 Y=1 误罚
  torch.testing.assert_close(p_s[0], torch.tensor(0.8 * 0.10**2 + 0.8 * 0.12**2), atol=1e-5, rtol=1e-5)

  # 校验新版混合 L 在 100 N·m 处的解析值：e = 100/130 - 0.68, mix = e + 4e^2, 8*mix + 4*(mix/8)
  e = 100.0 / 130.0 - 0.68
  mix = e + 4.0 * e * e
  expected_overload = 8.0 * mix + 4.0 * (mix / 8.0)
  actual_overload = p_sl[0] - p_s[0]
  torch.testing.assert_close(actual_overload, torch.tensor(expected_overload), atol=1e-5, rtol=1e-5)
  # 对比 4.5 在 100 N·m 处的旧值（2*(100/130-0.75)^2*(1+1/8) ≈ 0.00083），新量级提升 > 500x
  old_45_val = 2.0 * ((100.0 / 130.0 - 0.75) ** 2) * (1.0 + 1.0 / 8.0)
  assert float(actual_overload.detach()) > 500.0 * old_45_val

  p_sl.sum().backward()
  assert action.grad[0, 7] > 0 and action.grad[1].abs().sum() == 0
  assert pos.grad[1, 1, 2] < 0


def test_46_lr_schedule_and_dual_optimizer_update():
  """验证 50k 分阶段余弦学习率表与 set_actor_lr 同步更新 Adam(张量) 和 Muon(浮点)。"""
  assert actor_lr_for(0) == LR_SCHEDULE[0][1] == 6e-5
  assert actor_lr_for(19999) == 6e-5
  assert actor_lr_for(20000) == 4e-5
  assert actor_lr_for(30000) == 2.5e-5
  assert actor_lr_for(40000) == 1e-5
  assert actor_lr_for(160, smoke=True) == 1e-5

  net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
  learner = BpttPolicyLearner.__new__(BpttPolicyLearner)
  if hasattr(torch.optim, "Muon"):
    learner.actor_optimizers = build_optimizers([net], 6e-5, device="cpu")
  else:
    # 兼容无 Muon 的旧版 PyTorch 环境：用 Adam(tensor lr) + SGD(float lr) 模拟双优化器
    params = list(net.parameters())
    learner.actor_optimizers = [
      torch.optim.Adam(params[:2], lr=torch.tensor(6e-5)),
      torch.optim.SGD(params[2:], lr=6e-5),
    ]
  learner._update_from = lambda x: {}
  learner._graph_state = lambda: []
  # 确认同时包含张量 lr 与浮点 lr 两类优化器
  assert len(learner.actor_optimizers) == 2
  learner.set_actor_lr(2.5e-5)
  for opt in learner.actor_optimizers:
    for group in opt.param_groups:
      val = float(group["lr"].item()) if torch.is_tensor(group["lr"]) else float(group["lr"])
      assert abs(val - 2.5e-5) < 1e-12


def test_46_world_model_pad_3_columns_zero_output_parity(tmp_path):
  """验证 101->104 维世界模型 3 列零初始化迁移后，首层输出与父模型严格一致。"""
  old_w = torch.randn(32, 198)
  old_b = torch.randn(32)
  old_mean = torch.randn(101)
  old_scale = torch.ones(101)
  bundle = {
    "sim_context": {"mean": old_mean, "scale": old_scale},
    "dynamics": {
      "action_scale": torch.ones(29),
      "action_offset": torch.zeros(29),
      "mlp.0.weight": old_w,
      "mlp.0.bias": old_b,
    },
  }
  torch.save(bundle, tmp_path / "world_model.pt")

  class DummyDyn(nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer("action_scale", torch.ones(29))
      self.register_buffer("action_offset", torch.zeros(29))
      self.mlp = nn.Sequential(nn.Linear(201, 32))

  class DummyCtx(nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer("mean", torch.cat([old_mean, torch.tensor([0.79, 0.0125, 0.875])]))
      self.register_buffer("scale", torch.cat([old_scale, torch.tensor([0.21, 0.0225, 0.125])]))

  wm = SimpleNamespace(sim_context=DummyCtx(), dynamics=DummyDyn())
  load_world(wm, tmp_path)
  assert wm.dynamics.mlp[0].weight[:, -3:].abs().max().item() == 0.0
  torch.testing.assert_close(wm.dynamics.mlp[0].weight[:, :-3], old_w)
