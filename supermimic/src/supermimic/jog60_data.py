"""6.0-I label contract, checkpoint migration and reset distribution."""

import numpy as np
import torch


def expand_actor(state):
  result = dict(state)
  for suffix, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0), ("weight", 0.0)):
    key = (
      "encoders.velocity.0.weight"
      if suffix == "weight"
      else "goal_normalizers.velocity." + suffix
    )
    old = state[key]
    if old.ndim != 2 or old.shape[1] != 3:
      raise ValueError(f"Expected SL46 tensor {key}, got {old.shape}")
    result[key] = torch.cat((old, old.new_full((len(old), 1), fill)), dim=1)
  return result


def labels(path, motion):
  dev = motion.motion_ends.device
  with np.load(path / "jog_labels.npz") as d:
    if d["names"].tolist() != list(motion.motion_names) or not np.array_equal(
      d["ends"], motion.motion_ends.cpu().numpy()
    ):
      raise ValueError("6.0-I labels do not match packed motion order")
    phase, source, support, gate = [
      torch.as_tensor(d[k], device=dev) for k in ("phase", "source", "support", "gate")
    ]
  n = len(motion.root_pos_w)
  if (
    phase.shape != (n,)
    or source.shape != (n,)
    or support.shape != (n, 2)
    or gate.shape != (n,)
  ):
    raise ValueError("Invalid jog labels")
  commands = torch.zeros(n, 4, device=dev)
  commands[:, 3] = (phase == 1) | (phase == 2)
  motion.jog_commands = commands
  motion.f45_still = phase == 0
  return phase.long(), source.long(), support.bool(), gate.float()


def reset_table(phase, source, bins, motion_ends):
  # Only bins fully inside a single phase and clip. Exclude the last 0.4s.
  idx = torch.arange(bins + 1, device=phase.device) * (len(phase) - 2) // bins
  lo, hi = idx[:-1], idx[1:] - 1
  # Exclusive ends distinguish consecutive variants from the same source.
  clip = torch.searchsorted(motion_ends, lo, right=True)
  valid = (phase[lo] == phase[hi]) & (hi + 20 < motion_ends[clip])
  ids = torch.unique(source)
  primary = ~torch.isin(ids, ids.new_tensor([14, 15, 16]))
  group = ((source[lo, None] == ids) & valid[:, None])[:, :, None] & (
    phase[lo, None, None] == torch.arange(4, device=lo.device)
  )
  if not group.any(0).all() or primary.all() or not primary.any():
    raise ValueError("Need main and extension clips with all four reset phases")
  targets = []
  for stage, ratios in enumerate(
    ((0.15, 0.15, 0.55, 0.15), (0.10, 0.10, 0.70, 0.10), (0.15, 0.20, 0.45, 0.20))
  ):
    share = primary.float() / primary.sum()
    if stage:
      share = 0.8 * share + 0.2 * (~primary).float() / (~primary).sum()
    targets.append((share[:, None] * share.new_tensor(ratios)).flatten())
  return group.flatten(1).float(), torch.stack(targets), phase[lo]


def balance(probs, groups, target):
  p = probs.clamp_min(1e-10)
  return p * (groups @ (target / (groups.T @ p).clamp_min(1e-12)))
