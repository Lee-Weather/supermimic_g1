"""Per-env sim-context conditioning for the world model."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEGENERATE_HALF_WIDTH = 1e-3
"""Half-widths at or below this are treated as constant. Float32 ULP for
O(1) values is ~1e-7; dividing ``(raw - mean)`` by ``half_width`` amplifies
that noise by ``1/half_width``. At 1e-3 the worst-case amplified noise is
~1e-4 — well below the [-1, 1] signal range. Below ~1e-6 the noise
overwhelms the signal entirely. All default DR ranges
(foot_friction ±0.45, base_com ±0.025–0.05, encoder_bias ±0.01) clear
this threshold."""


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
  """Range → (mean, scale). Half-widths below the precision floor get
  scale=1.0 so ``(raw - mean) ≈ 0`` instead of amplifying float-ULP noise."""
  assert hi >= lo, f"empty range: lo={lo}, hi={hi}"
  half = (hi - lo) / 2.0
  return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


class SimContextSpec(ABC):
  name: str
  dim: int

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    """Resolve indices and ``dim``; return each column's DR range ``(lo, hi)``."""
    ...

  @abstractmethod
  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return raw per-env values of shape ``(num_envs, dim)``."""
    ...

  @staticmethod
  def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
    """Asset-local entity index → mjModel global index. DR writes at global
    ids; reading at asset-local silently returns an unrandomized neighbor."""
    return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


class FootFrictionSpec(SimContextSpec):
  """Per-env tangential foot friction read from one matching geom.

  mjlab's ``foot_friction`` event uses ``shared_random=True``, so all matching
  geoms in one env carry the same value; we read from the first match.
  """

  name = "foot_friction"
  dim = 1

  def __init__(self) -> None:
    self._geom_idx: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"FootFrictionSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]

    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    pattern = asset_cfg.geom_names
    if isinstance(pattern, str):
      pat = re.compile(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
    elif isinstance(pattern, (list, tuple)) and pattern:
      name_set = set(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if name in name_set]
    else:
      raise ValueError(f"FootFrictionSpec: '{self.name}' has empty geom_names")
    if not matches:
      raise ValueError(
        f"FootFrictionSpec: no geoms in '{asset_cfg.name}' match {pattern!r}"
      )
    self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
    return [ranges[0] if isinstance(ranges, dict) else ranges]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._geom_idx is None:
      raise RuntimeError("FootFrictionSpec.read() called before bind()")
    return env.sim.model.geom_friction[:, self._geom_idx : self._geom_idx + 1, 0]


class CoMOffsetSpec(SimContextSpec):
  name = "base_com"
  dim = 3

  def __init__(self) -> None:
    self._body_id: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"CoMOffsetSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]
    asset_cfg = params["asset_cfg"]
    if len(asset_cfg.body_names) != 1:
      raise ValueError(
        f"CoMOffsetSpec: expected exactly 1 body_name, got {asset_cfg.body_names!r}"
      )
    body_name = asset_cfg.body_names[0]
    asset = env.scene[asset_cfg.name]
    self._body_id = self._global_entity_id(
      asset, "body", asset.body_names.index(body_name)
    )
    return [ranges[i] for i in range(self.dim)]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_id is None:
      raise RuntimeError("CoMOffsetSpec.read() called before bind()")
    return env.sim.model.body_ipos[:, self._body_id, :]


class EncoderBiasSpec(SimContextSpec):
  name = "encoder_bias"
  dim = 0  # set in bind() from asset.num_joints

  def __init__(self) -> None:
    self._asset_name: str | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"EncoderBiasSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    self._asset_name = asset_cfg.name
    self.dim = env.scene[self._asset_name].num_joints
    return [params["bias_range"]] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._asset_name is None:
      raise RuntimeError("EncoderBiasSpec.read() called before bind()")
    return env.scene[self._asset_name].data.encoder_bias


class PdGainsSpec(SimContextSpec):
  """按事件读取对应关节的 kp / kd 相对标称值的缩放系数。"""

  def __init__(self, event_name: str) -> None:
    self.name = event_name
    self.dim = 0
    self._ctrl_ids: torch.Tensor | None = None
    self._default_kp: torch.Tensor | None = None
    self._default_neg_kd: torch.Tensor | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"PdGainsSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    joint_id_set: set[int] | None = None
    if asset_cfg.joint_names is not None:
      jids, _ = asset.find_joints(asset_cfg.joint_names)
      joint_id_set = set(jids)

    ctrl_ids_list: list[int] = []
    for act in asset.actuators:
      cids = act.global_ctrl_ids.tolist()
      if joint_id_set is not None:
        tids = act.target_ids.tolist()
        cids = [c for c, j in zip(cids, tids, strict=True) if j in joint_id_set]
      ctrl_ids_list.extend(cids)
    if not ctrl_ids_list:
      raise ValueError(f"PdGainsSpec: '{self.name}' matched zero actuator channels")

    self._ctrl_ids = torch.tensor(ctrl_ids_list, dtype=torch.long, device=env.device)
    default_gainprm = env.sim.get_default_field("actuator_gainprm").to(env.device)
    default_biasprm = env.sim.get_default_field("actuator_biasprm").to(env.device)
    self._default_kp = default_gainprm[self._ctrl_ids, 0].clamp(min=1e-6)
    self._default_neg_kd = default_biasprm[self._ctrl_ids, 2].clamp(max=-1e-6)
    n = len(ctrl_ids_list)
    self.dim = 2 * n
    kp_range = tuple(params["kp_range"])
    kd_range = tuple(params["kd_range"])
    return [kp_range] * n + [kd_range] * n

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._ctrl_ids is None or self._default_kp is None or self._default_neg_kd is None:
      raise RuntimeError(f"PdGainsSpec({self.name}).read() called before bind()")
    if hasattr(self, "original"):
      return self.original
    kp_scale = env.sim.model.actuator_gainprm[:, self._ctrl_ids, 0] / self._default_kp
    kd_scale = env.sim.model.actuator_biasprm[:, self._ctrl_ids, 2] / self._default_neg_kd
    return torch.cat([kp_scale, kd_scale], dim=-1)


class JointScaleFieldSpec(SimContextSpec):
  """读取关节被动物理场（dof_frictionloss / dof_damping）相对标称值的缩放系数。"""

  def __init__(self, event_name: str, model_field: str) -> None:
    self.name = event_name
    self._model_field = model_field
    self.dim = 0
    self._dof_ids: torch.Tensor | None = None
    self._default_vals: torch.Tensor | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"JointScaleFieldSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    jids, _ = asset.find_joints(asset_cfg.joint_names)
    if not jids:
      raise ValueError(f"JointScaleFieldSpec: '{self.name}' matched zero joints")
    dof_ids = [int(asset.indexing.joint_v_adr[j].item()) for j in jids]
    self._dof_ids = torch.tensor(dof_ids, dtype=torch.long, device=env.device)
    default_field = env.sim.get_default_field(self._model_field).to(env.device)
    self._default_vals = default_field[self._dof_ids].clamp(min=1e-6)
    self.dim = len(dof_ids)
    r = params["ranges"]
    rng = r[0] if isinstance(r, dict) else tuple(r)
    return [rng] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._dof_ids is None or self._default_vals is None:
      raise RuntimeError(f"JointScaleFieldSpec({self.name}).read() called before bind()")
    field = getattr(env.sim.model, self._model_field)
    return field[:, self._dof_ids] / self._default_vals


class BodyMassScaleSpec(SimContextSpec):
  """读取 dr.pseudo_inertia 或 dr.body_mass 对应的连杆质量缩放系数。"""

  def __init__(self, event_name: str) -> None:
    self.name = event_name
    self.dim = 0
    self._body_ids: torch.Tensor | None = None
    self._default_mass: torch.Tensor | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"BodyMassScaleSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    local_ids, _ = asset.find_bodies(asset_cfg.body_names)
    if not local_ids:
      raise ValueError(f"BodyMassScaleSpec: '{self.name}' matched zero bodies")
    global_ids = [self._global_entity_id(asset, "body", b) for b in local_ids]
    self._body_ids = torch.tensor(global_ids, dtype=torch.long, device=env.device)
    default_mass = env.sim.get_default_field("body_mass").to(env.device)
    self._default_mass = default_mass[self._body_ids].clamp(min=1e-6)
    self.dim = len(global_ids)
    if "alpha_range" in params:
      a_lo, a_hi = params["alpha_range"]
      rng = (math.exp(2.0 * a_lo), math.exp(2.0 * a_hi))
    else:
      r = params["ranges"]
      rng = r[0] if isinstance(r, dict) else tuple(r)
    return [rng] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_ids is None or self._default_mass is None:
      raise RuntimeError(f"BodyMassScaleSpec({self.name}).read() called before bind()")
    return env.sim.model.body_mass[:, self._body_ids] / self._default_mass


class SimContext(nn.Module):
  def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
    super().__init__()
    self.specs = list(specs)
    stats = [_mean_scale(lo, hi) for lo, hi in ranges]
    self.register_buffer("mean", torch.tensor([m for m, _ in stats]))
    self.register_buffer("scale", torch.tensor([s for _, s in stats]))

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> SimContext:
    """Discover, build, bind, and validate from the env's active DR events.

    Spec order here is the column layout of the normalized context: the replay
    buffer's ``sim_ctx`` field and the Dynamics input.
    """
    factories: tuple[tuple[str, Callable[[], SimContextSpec]], ...] = (
      ("foot_friction", FootFrictionSpec),
      ("base_com", CoMOffsetSpec),
      ("encoder_bias", EncoderBiasSpec),
      ("pd_gains_leg_lumbar", lambda: PdGainsSpec("pd_gains_leg_lumbar")),
      ("pd_gains_ankle", lambda: PdGainsSpec("pd_gains_ankle")),
      (
        "leg_joint_friction",
        lambda: JointScaleFieldSpec("leg_joint_friction", "dof_frictionloss"),
      ),
      (
        "leg_joint_damping",
        lambda: JointScaleFieldSpec("leg_joint_damping", "dof_damping"),
      ),
      ("body_mass_scale", lambda: BodyMassScaleSpec("body_mass_scale")),
    )
    specs = [make() for name, make in factories if name in env.cfg.events]
    if "f45" in env.cfg.events:
      from supermimic.f45 import OutputSpec
      specs.append(OutputSpec())
    elif "f62" in env.cfg.events or "f62b" in env.cfg.events or "f63" in env.cfg.events or "f63b" in env.cfg.events or "f64" in env.cfg.events or "f64b" in env.cfg.events or "f65" in env.cfg.events or "f65b" in env.cfg.events:
      from supermimic.f62 import OutputSpec62
      specs.append(OutputSpec62())
    elif "f61" in env.cfg.events or "f61b" in env.cfg.events:
      from supermimic.f61 import OutputSpec61
      specs.append(OutputSpec61())
    elif "f46" in env.cfg.events or "f50" in env.cfg.events or "f51" in env.cfg.events or "f52" in env.cfg.events:
      from supermimic.f46 import OutputSpec46
      specs.append(OutputSpec46())
    if not specs:
      raise RuntimeError(
        "No sim_ctx specs derived from env.cfg.events. "
        "Enable at least one DR event (foot_friction, base_com, encoder_bias) "
        "in the task cfg."
      )
    return cls(specs, [r for s in specs for r in s.bind(env)]).to(env.device)

  @property
  def output_dim(self) -> int:
    return sum(spec.dim for spec in self.specs)

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Normalized per-env context ``(num_envs, output_dim)``, in spec order."""
    return (torch.cat([s.read(env) for s in self.specs], -1) - self.mean) / self.scale

  def find(self, name: str) -> slice | None:
    """The columns spec ``name`` occupies in a normalized context."""
    offset = 0
    for spec in self.specs:
      if spec.name == name:
        return slice(offset, offset + spec.dim)
      offset += spec.dim
    return None

  def denormalize(self, sim_ctx: torch.Tensor, columns: slice) -> torch.Tensor:
    """Raw values of ``columns`` in the normalized context ``sim_ctx``."""
    return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]
