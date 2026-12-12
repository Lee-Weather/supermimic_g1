"""Small CPU regressions for the 4.5 walk experiments."""
from types import SimpleNamespace

import torch

from supermimic.f45 import Walk45, phase_labels


def test_stationary_gate_respects_clip_boundary_and_stopping_grace():
  commands = torch.zeros(160, 3)
  commands[20:60, 0] = .60
  commands[119, 2] = .5
  still, gate, labels, forward = phase_labels(commands, torch.tensor([120, 160]))
  assert still[0] and not still[20] and forward[20]
  assert gate[19] == 1 and gate[20] == 0
  assert gate[84] == 0 and gate[85] > 0 and gate[99] == 1
  assert gate[119] == 0 and gate[120] == 1
  assert labels[120] == 0


def test_adaptive_sampling_preserves_stratum_mass():
  obj = Walk45.__new__(Walk45)
  obj.bin_labels = torch.tensor([0, 0, 1, 2, 2, 3])
  obj.onehot = torch.nn.functional.one_hot(obj.bin_labels, 4).float()
  obj.proportions = torch.tensor([.2, .2, .5, .1])
  w = obj.weights(torch.tensor([1., 2., 5., 4., 4., 3.]))
  torch.testing.assert_close(w @ obj.onehot, obj.proportions)
  assert w[1] == 2 * w[0]


def test_gait_stand_and_load_gradients_are_separable():
  obj = Walk45.__new__(Walk45)
  obj.legs = torch.arange(8)
  obj.waist, obj.feet, obj.torso = 8, [1, 2], 3
  obj.gate = torch.tensor([1., 0.])
  obj.forward = torch.tensor([False, True])
  obj.kcol, obj.dcol = torch.arange(8), torch.arange(8, 16)
  obj.kp, obj.kd, obj.limit = 100., 5., 130.
  obj.bounds = torch.tensor([[-2., 2.]] * 8)
  obj.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.ones(16))
  obj.dyn = SimpleNamespace(proc=lambda x: x)
  pos = torch.zeros(2, 4, 3)
  pos[:, :, 2] = .034
  ref_pos = pos.clone()
  ref_pos[1, 1, 2] += .04
  pos.requires_grad_()
  vel = torch.zeros_like(pos)
  vel[0, 0, 0], vel[1, 1, 0] = .3, .8
  rot = torch.eye(3).expand(2, 4, 3, 3)
  state = torch.zeros(2, 58)
  action = torch.zeros(2, 29)
  action[0, 7] = 1.2
  action.requires_grad_()
  args = (torch.arange(2), (pos, rot, vel, None), (ref_pos, None, vel, None),
          state, state, action, torch.zeros(2, 16))
  def evaluate(s, l):
    obj.stand, obj.load = s, l
    return obj.penalty(*args)[0]
  w0, ws, wl, wsl = [evaluate(*flags) for flags in ((0, 0), (1, 0), (0, 1), (1, 1))]
  torch.testing.assert_close(wsl, ws + wl - w0)
  assert ws[0] > w0[0] and wl[0] > w0[0]
  assert w0[1] > 0 and wsl[1] == w0[1]
  wsl.sum().backward()
  assert action.grad[0, 7] > 0 and action.grad[1].abs().sum() == 0
  assert pos.grad[1, 1, 2] < 0
