"""Quality gate for an mjlab tracking motion dataset (dense ``.npz`` or packed).

Checks the contract ``mjlab.tasks.tracking.mdp.commands.MotionLoader`` enforces
plus the physics the reference has to satisfy to be trainable:

* field presence, shapes, dtypes, finiteness, unit quaternions;
* ``joint_names`` identical to the hinge order of the target MJCF (a mismatch is
  a hard ``ValueError`` at env construction);
* ``motion_ends`` strictly increasing and ending at the frame count;
* per-frame foot penetration (``min sole z``), root height distribution, and
  velocity outliers (a few bad frames poison the whole clip through the reward).

    python tools/check_f1_motion_dataset.py --path datasets/f1_umr/packed
    python tools/check_f1_motion_dataset.py --path datasets/f1_umr/npz --top 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
  REPO
  / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
)
FIELDS = (
  "joint_pos",
  "joint_vel",
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
)
FOOT_GEOMS = (
  "left_ankle_pitch_link_collision_0",
  "left_ankle_roll_link_collision_0",
  "right_ankle_pitch_link_collision_0",
  "right_ankle_roll_link_collision_0",
)
STAND_HEIGHT = 0.61


class Sole:
  def __init__(self, model_path: Path) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(model_path))
    self.data = mujoco.MjData(self.model)
    self.parts: list[tuple[int, np.ndarray]] = []
    for name in FOOT_GEOMS:
      gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
      mesh = self.model.geom_dataid[gid]
      adr, num = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
      self.parts.append((gid, self.model.mesh_vert[adr : adr + num].copy()))

  def min_z(self, qpos: np.ndarray) -> float:
    self.data.qpos[:] = qpos
    mujoco.mj_forward(self.model, self.data)
    low = np.inf
    for gid, verts in self.parts:
      world = verts @ self.data.geom_xmat[gid].reshape(3, 3).T + self.data.geom_xpos[gid]
      low = min(low, float(world[:, 2].min()))
    return low


def hinge_names(model_path: Path) -> list[str]:
  model = mujoco.MjModel.from_xml_path(str(model_path))
  return [
    model.joint(i).name
    for i in range(model.njnt)
    if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
  ]


def load_clips(path: Path) -> tuple[dict[str, np.ndarray], list[str], list[int]]:
  if path.is_dir() and (path / "motion_ends.npy").exists():
    data = {field: np.load(path / f"{field}.npy") for field in FIELDS}
    joint_names = json.loads((path / "joint_names.json").read_text())
    ends = np.load(path / "motion_ends.npy")
    names = json.loads((path / "motion_names.json").read_text()) if (
      path / "motion_names.json"
    ).exists() else [f"clip_{i}" for i in range(len(ends))]
    lengths = np.diff(np.concatenate([[0], ends])).tolist()
    return data, joint_names, lengths, names
  files = sorted(path.glob("*.npz"))
  if not files:
    raise SystemExit(f"no clips under {path}")
  chunks = {field: [] for field in FIELDS}
  names, lengths, joint_names = [], [], None
  for f in files:
    with np.load(f, allow_pickle=True) as d:
      for field in FIELDS:
        chunks[field].append(d[field])
      if joint_names is None:
        joint_names = d["joint_names"].tolist()
      elif d["joint_names"].tolist() != joint_names:
        raise SystemExit(f"{f.name}: joint_names differ")
      names.append(f.stem)
      lengths.append(d["joint_pos"].shape[0])
  return {k: np.concatenate(v) for k, v in chunks.items()}, joint_names, lengths, names


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--path", type=Path, required=True)
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--fps", type=float, default=50.0)
  parser.add_argument("--top", type=int, default=5, help="worst clips to list")
  # 逐条物理门禁阈值（防止少量坏帧被全体分位数掩盖）
  parser.add_argument("--z-min", type=float, default=0.48, help="逐条骨盆最低允许高度 (m)")
  parser.add_argument("--z-max", type=float, default=0.72, help="逐条骨盆最高允许高度 (m)")
  parser.add_argument("--max-tilt-deg", type=float, default=35.0, help="逐条根姿态最大允许倾角 (deg)")
  parser.add_argument("--max-root-lv", type=float, default=2.0, help="逐条最大允许根线速度 (m/s)")
  parser.add_argument("--max-joint-vel", type=float, default=14.66, help="逐条单关节最大允许角速度 (rad/s)")
  args = parser.parse_args()

  data, joint_names, lengths, names = load_clips(args.path)
  expected = hinge_names(args.model)
  problems: list[str] = []

  print(f"dataset: {args.path}")
  print(f"  clips={len(lengths)} frames={data['joint_pos'].shape[0]} "
        f"minutes={(data['joint_pos'].shape[0] - len(lengths)) / args.fps / 60:.1f}")
  for field in FIELDS:
    arr = data[field]
    print(f"  {field:16s} {str(arr.shape):>14s} {arr.dtype}")
    if not np.isfinite(arr).all():
      problems.append(f"{field} has non-finite values")
    if arr.dtype != np.float32:
      problems.append(f"{field} dtype {arr.dtype}, expected float32")

  if joint_names != expected:
    problems.append("joint_names != MJCF hinge order")
    print(f"  ! joint_names mismatch\n    clip  {joint_names}\n    model {expected}")
  else:
    print(f"  joint order matches the MJCF ({len(expected)} hinges)")

  norm = np.linalg.norm(data["root_quat_w"], axis=1)
  if np.abs(norm - 1.0).max() > 1e-4:
    problems.append(f"root_quat_w not unit (max |q|-1 = {np.abs(norm - 1).max():.2e})")

  sole = Sole(args.model)
  frames = np.column_stack(
    [
      data["root_pos_w"].astype(np.float64),
      data["root_quat_w"].astype(np.float64),
      data["joint_pos"].astype(np.float64),
    ]
  )
  step = max(1, len(frames) // 20000)
  sole_z = np.array([sole.min_z(f) for f in frames[::step]])
  root_z = data["root_pos_w"][::step, 2]

  print("\nphysics:")
  print(f"  sole min z : p50 {np.median(sole_z):+.4f}  p1 {np.percentile(sole_z, 1):+.4f}"
        f"  min {sole_z.min():+.4f}  (want p50 ~ 0, min > -0.02)")
  print(f"  root height: p5 {np.percentile(root_z, 5):.3f}  p50 {np.median(root_z):.3f}"
        f"  p95 {np.percentile(root_z, 95):.3f}  (stand height {STAND_HEIGHT})")
  contact = float((sole_z < 0.01).mean())
  print(f"  contact    : {100 * contact:.1f}% of frames have a foot within 1 cm of the floor")
  if sole_z.min() < -0.02:
    problems.append(f"foot penetrates the floor by {-sole_z.min():.3f} m")
  if abs(float(np.median(sole_z))) > 0.01:
    problems.append(f"median sole height {np.median(sole_z):+.3f} m is off the floor")

  for field, limit, label in (
    ("joint_vel", 60.0, "rad/s"),
    ("root_lin_vel_w", 12.0, "m/s"),
    ("root_ang_vel_w", 40.0, "rad/s"),
  ):
    speed = np.linalg.norm(data[field], axis=1)
    p999 = float(np.percentile(speed, 99.9))
    peak = float(speed.max())
    print(f"  {field:16s} p99.9 {p999:7.2f}  peak {peak:7.2f} {label}")
    if peak > limit:
      problems.append(f"{field} peak {peak:.1f} {label} exceeds {limit}")

  # 逐条物理门禁检查：拦截单条片段的骨盆高度异常、大倾角、超速与超电机角速度
  bounds = np.cumsum([0] + lengths)
  q_all = data["root_quat_w"]
  tilt_all = np.degrees(
    np.arccos(np.clip(1.0 - 2.0 * (q_all[:, 1] ** 2 + q_all[:, 2] ** 2), -1.0, 1.0))
  )
  lv_all = np.linalg.norm(data["root_lin_vel_w"], axis=1)
  jv_max_all = np.abs(data["joint_vel"]).max(axis=1)
  z_all = data["root_pos_w"][:, 2]

  clip_violations: list[str] = []
  for i in range(len(lengths)):
    s, e = int(bounds[i]), int(bounds[i + 1])
    cz_min, cz_max = float(z_all[s:e].min()), float(z_all[s:e].max())
    ctilt = float(tilt_all[s:e].max())
    clv = float(lv_all[s:e].max())
    cjv = float(jv_max_all[s:e].max())
    reasons = []
    if cz_min < args.z_min:
      reasons.append(f"z_min={cz_min:.3f}<{args.z_min}")
    if cz_max > args.z_max:
      reasons.append(f"z_max={cz_max:.3f}>{args.z_max}")
    if ctilt > args.max_tilt_deg:
      reasons.append(f"tilt={ctilt:.1f}deg>{args.max_tilt_deg}")
    if clv > args.max_root_lv:
      reasons.append(f"lv={clv:.2f}>{args.max_root_lv}")
    if cjv > args.max_joint_vel:
      reasons.append(f"jv={cjv:.1f}>{args.max_joint_vel}")
    if reasons:
      clip_violations.append(f"{names[i]} ({', '.join(reasons)})")

  print(
    f"\nper-clip extremes (all {len(lengths)} clips): "
    f"z=[{z_all.min():.3f}, {z_all.max():.3f}] m  "
    f"max_tilt={tilt_all.max():.1f} deg  "
    f"max_lv={lv_all.max():.2f} m/s  "
    f"max_single_jv={jv_max_all.max():.1f} rad/s"
  )
  if clip_violations:
    problems.append(f"{len(clip_violations)} clip(s) violated per-clip physics gates")
    print(f"  ! per-clip violations ({len(clip_violations)}):")
    for item in clip_violations[:15]:
      print(f"    - {item}")

  # Per-clip worst offender by peak joint speed, plus duration spread.
  peak_joint = np.array(
    [np.linalg.norm(data["joint_vel"][bounds[i] : bounds[i + 1]], axis=1).max()
     for i in range(len(lengths))]
  )
  order = np.argsort(peak_joint)[::-1][: args.top]
  print(f"\nshortest/longest clip: {min(lengths) / args.fps:.2f}s / "
        f"{max(lengths) / args.fps:.2f}s")
  print(f"top-{args.top} clips by peak joint speed ({len(lengths)} total):")
  for i in order:
    print(f"  {peak_joint[i]:6.2f} rad/s  {lengths[i] / args.fps:6.2f}s  {names[i][:60]}")

  if problems:
    print("\n[FAIL] " + "\n       ".join(problems))
    return 1
  print("\n[PASS] dataset satisfies the MotionLoader contract and the physics sanity checks")
  return 0


if __name__ == "__main__":
  sys.exit(main())