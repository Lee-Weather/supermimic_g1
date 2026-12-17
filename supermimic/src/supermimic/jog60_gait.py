"""F1-29 in-place contact terms, using the same four collision meshes as build_jog60."""

import mujoco
import numpy as np
import torch


def mesh_points(model, name):
  # mjlab may prefix entity names with the robot namespace.
  ids = [i for i in range(model.ngeom) if model.geom(i).name.split("/")[-1] == name]
  if len(ids) != 1 or model.geom_type[ids[0]] != mujoco.mjtGeom.mjGEOM_MESH:
    raise ValueError(f"Expected one collision mesh for {name}")
  g = ids[0]
  mesh = model.geom_dataid[g]
  start = model.mesh_vertadr[mesh]
  vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
  rotation = np.empty(9)
  mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
  return model.geom_bodyid[g], vertices @ rotation.reshape(3, 3).T + model.geom_pos[g]


class JogGait:
  gait_metric_names = (
    "contact",
    "flight",
    "landing",
    "drift",
    "ref_air_ratio",
    "pred_air_ratio",
  )

  @torch.no_grad()
  def init_geometry(self, model, motion):
    self.roll_columns = []
    self.meshes = []
    for side in ("left", "right"):
      roll, rv = mesh_points(model, side + "_ankle_roll_link_collision_0")
      pitch, pv = mesh_points(model, side + "_ankle_pitch_link_collision_0")
      # Only the roll link is in the tracked body list. F1's roll hinge
      # shares the pitch origin, rotates around +X and has zero reference.
      j = model.body_jntadr[roll]
      if not (
        model.body_parentid[roll] == pitch
        and model.body_jntnum[roll] == 1
        and np.allclose(model.body_pos[roll], 0)
        and np.allclose(model.body_quat[roll], [1, 0, 0, 0])
        and np.allclose(model.jnt_pos[j], 0)
        and np.allclose(model.jnt_axis[j], [1, 0, 0])
        and np.isclose(model.qpos0[model.jnt_qposadr[j]], 0)
      ):
        raise ValueError(f"Unsupported {side} ankle transform")
      self.roll_columns.append(motion.fk.joint_names.index(side + "_ankle_roll_joint"))
      self.meshes.append(
        tuple(motion.joint_pos.new_tensor(v.T.copy()) for v in (rv, pv))
      )

    # Compute once, outside the CUDA graph. The FK returns wxyz quaternions.
    heights = []
    for ix in torch.arange(len(motion.joint_pos), device=motion.joint_pos.device).split(
      2048
    ):
      pos, quat, _, _ = motion.body_state(ix)
      w, x, y, z = quat[:, self.feet].unbind(-1)
      rz = torch.stack(
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1
      )
      heights.append(self.clearance(pos[:, self.feet, 2], rz, motion.joint_pos[ix]))
    self.ref_height = torch.cat(heights)

  def clearance(self, ankle_z, rz, q):
    # World vertical expressed in each local body frame. Min projection
    # over vertices is differentiable almost everywhere, including in swing.
    a = q[:, self.roll_columns]
    x, y, z = rz.unbind(-1)
    pitch_z = torch.stack((x, y * a.cos() - z * a.sin(), y * a.sin() + z * a.cos()), -1)
    low = []
    for i, (roll, pitch) in enumerate(self.meshes):
      r = (rz[:, i] @ roll).amin(-1)
      p = (pitch_z[:, i] @ pitch).amin(-1)
      low.append(torch.minimum(r, p))
    return ankle_z + torch.stack(low, -1)

  def gait_penalty(self, frames, body, reference, after, toe, heel):
    pos, rot, vel, _ = body
    foot_v = vel[:, self.feet]
    height = self.clearance(pos[:, self.feet, 2], rot[:, self.feet, 2], after)
    active = self.forward[frames]
    support = self.support[frames]
    air = ~support.any(-1)
    contact = (
      support
      * (
        100.0 * (height - 0.005).relu().square()
        + 0.03 * foot_v[..., :2].square().sum(-1)
      )
    ).sum(-1)
    target = self.ref_height[frames].amin(-1).clamp_min(0.0)
    flight = air * 200.0 * (target - height.amin(-1)).relu().square()
    landing = 0.025 * ((height < 0.025) * (-foot_v[..., 2] - 0.45).relu().square()).sum(
      -1
    )
    drift = 0.4 * (pos[:, 0, :2] - reference[0][:, 0, :2]).square().sum(-1)
    terms = tuple(active * v for v in (contact, flight, landing, drift))
    # Rates include all sampled frames; the prediction is a geometric proxy,
    # not the 1 kHz contact-based acceptance metric.
    pred_air = (height > 0.0025).all(-1)
    details = tuple(v.mean() for v in terms) + (
      (active & air).float().mean(),
      (active & pred_air).float().mean(),
    )
    return sum(terms), details
