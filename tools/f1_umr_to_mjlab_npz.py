"""Convert UMR retargeted F1-29 clips into mjlab tracking motion ``.npz`` files.

Input: ``E:/umr/umr_data/F1/<category>/<clip>_weichai_f1_29.npz`` with

* ``qpos`` ``(T, 36)`` = 3 root position + 4 root quaternion (wxyz) + 29 hinges,
* ``fps`` (source rate: 120 Hz for ACCAD/CMU, 30/50/60/90 for the rest),
* ``robot_joint_names`` -- must equal the hinge order of the mjlab F1 MJCF.

Output: the layout ``MotionLoader`` reads -- ``root_pos_w``, ``root_quat_w``
(wxyz), ``root_lin_vel_w``, ``root_ang_vel_w``, ``joint_pos``, ``joint_vel`` and
``joint_names`` -- resampled to one control rate (default 50 Hz, matching mjlab's
0.005 s timestep x 4 decimation).

Two steps matter and are easy to get wrong:

1. **Resampling.** Positions and joints interpolate linearly, the root quaternion
   slerps. Velocities are differentiated *after* resampling, so they describe the
   50 Hz signal the controller actually sees.
2. **Grounding.** UMR places the robot using its own ground plane, but the soles
   float on most clips (measured: median sole clearance 0-3.6 cm, 30-78 % of
   frames with both feet >2 cm up). The fix is the same one that rescued the G1
   dataset: subtract the *rolling* minimum sole height (+-0.3 s, so the pelvis
   bobs with the stride instead of being flattened) from the root height.

     python tools/f1_umr_to_mjlab_npz.py --limit 3        # smoke a few clips
     python tools/f1_umr_to_mjlab_npz.py --pack           # full conversion + pack
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(r"E:/umr/umr_data/F1")
DEFAULT_OUTPUT = REPO / "datasets/f1_umr/npz"
DEFAULT_MODEL = (
  REPO
  / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls/f1_29.xml"
)

# Categories that are not locomotion: dance, getting-up, kicking. Kept out of the
# default conversion; pass --all to include them. `_deferred` marks clips the UMR
# delivery report held back (bad contacts), so they stay out unless asked for.
NON_LOCOMOTION = ("100style_locomotion", "lafan1_dance", "hiphi_getting_up",
                  "omnicontact_kick", "_deferred")

FOOT_GEOMS = (
  "left_ankle_pitch_link_collision_0",
  "left_ankle_roll_link_collision_0",
  "right_ankle_pitch_link_collision_0",
  "right_ankle_roll_link_collision_0",
)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack(
    (
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ),
    axis=-1,
  )


def slerp(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
  """Short-arc slerp; ``weight`` has shape ``(n, 1)``."""
  dot = np.sum(a * b, axis=-1, keepdims=True)
  b = np.where(dot < 0, -b, b)
  dot = np.clip(np.abs(dot), 0.0, 1.0)
  theta = np.arccos(dot)
  sin_theta = np.sin(theta)
  near = sin_theta < 1e-6
  scale_a = np.where(near, 1 - weight, np.sin((1 - weight) * theta) / np.where(near, 1, sin_theta))
  scale_b = np.where(near, weight, np.sin(weight * theta) / np.where(near, 1, sin_theta))
  return a * scale_a + b * scale_b


def angular_velocity(quats: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity from consecutive orientations (wxyz)."""
  conj = np.array([1.0, -1.0, -1.0, -1.0])
  relative = quat_mul(quats[2:], quats[:-2] * conj)
  relative = np.where(relative[..., :1] < 0, -relative, relative)
  omega = np.zeros_like(quats[..., 1:])
  omega[1:-1] = 2.0 * relative[..., 1:] / (2.0 * dt)
  omega[0], omega[-1] = omega[1], omega[-2]
  return omega


def resample(qpos: np.ndarray, source_fps: float, target_fps: float) -> np.ndarray:
  frames = len(qpos)
  duration = (frames - 1) / source_fps
  count = max(2, int(round(duration * target_fps)) + 1)
  times = np.minimum(np.arange(count) / target_fps, duration)
  source_times = np.arange(frames) / source_fps
  out = np.empty((count, qpos.shape[1]))
  out[:, :3] = np.stack(
    [np.interp(times, source_times, qpos[:, i]) for i in range(3)], axis=-1
  )
  index = np.clip(np.searchsorted(source_times, times), 1, frames - 1)
  lo, hi = index - 1, index
  span = source_times[hi] - source_times[lo]
  local = np.where(span > 0, (times - source_times[lo]) / np.where(span > 0, span, 1), 0.0)
  out[:, 3:7] = slerp(qpos[lo, 3:7], qpos[hi, 3:7], local[:, None])
  out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=-1, keepdims=True)
  out[:, 7:] = np.stack(
    [np.interp(times, source_times, qpos[:, i]) for i in range(7, qpos.shape[1])],
    axis=-1,
  )
  return out


class SoleHeights:
  """Lowest world-z of the foot collision meshes, per qpos frame."""

  def __init__(self, model_path: Path) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(model_path))
    self.data = mujoco.MjData(self.model)
    self.parts: list[tuple[int, np.ndarray]] = []
    for name in FOOT_GEOMS:
      gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
      if gid < 0:
        raise SystemExit(f"missing foot geom {name} in {model_path}")
      mesh = self.model.geom_dataid[gid]
      adr, num = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
      self.parts.append((gid, self.model.mesh_vert[adr : adr + num].copy()))

  def __call__(self, qpos: np.ndarray) -> float:
    self.data.qpos[:] = qpos
    mujoco.mj_forward(self.model, self.data)
    lowest = np.inf
    for gid, verts in self.parts:
      world = verts @ self.data.geom_xmat[gid].reshape(3, 3).T + self.data.geom_xpos[gid]
      lowest = min(lowest, float(world[:, 2].min()))
    return lowest

  def series(self, frames: np.ndarray) -> np.ndarray:
    return np.array([self(f) for f in frames])


def rolling_min(values: np.ndarray, half_window: int) -> np.ndarray:
  """Centered sliding-window minimum, edges replicated."""
  pad = np.pad(values, half_window, mode="edge")
  windows = np.lib.stride_tricks.sliding_window_view(pad, 2 * half_window + 1)
  return windows.min(axis=-1)


def convert_clip(
  qpos: np.ndarray,
  source_fps: float,
  target_fps: float,
  sole: SoleHeights,
  joint_names: list[str],
  window_s: float,
) -> dict[str, np.ndarray]:
  frames = resample(qpos, source_fps, target_fps)
  joint_pos = frames[:, 7:]

  sole_z = sole.series(frames)
  shift = rolling_min(sole_z, max(1, int(round(window_s * target_fps / 2))))
  root_pos = frames[:, :3].copy()
  root_pos[:, 2] -= shift
  root_pos[:, :2] -= root_pos[0, :2]  # start every clip at the world origin

  dt = 1.0 / target_fps
  root_quat = frames[:, 3:7]
  return {
    "fps": np.array([target_fps], dtype=np.float32),
    "joint_pos": joint_pos.astype(np.float32),
    "joint_vel": np.gradient(joint_pos, dt, axis=0).astype(np.float32),
    "root_pos_w": root_pos.astype(np.float32),
    "root_quat_w": root_quat.astype(np.float32),
    "root_lin_vel_w": np.gradient(root_pos, dt, axis=0).astype(np.float32),
    "root_ang_vel_w": angular_velocity(root_quat, dt).astype(np.float32),
    "joint_names": np.array(joint_names),
  }


def pack(npz_dir: Path, packed_dir: Path) -> None:
  files = sorted(npz_dir.glob("*.npz"))
  fields = (
    "joint_pos",
    "joint_vel",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
  )
  packed_dir.mkdir(parents=True, exist_ok=True)
  names, lengths, joint_names = [], [], None
  for field in fields:
    chunks = []
    for path in files:
      with np.load(path, allow_pickle=True) as data:
        if joint_names is None:
          joint_names = data["joint_names"].tolist()
        elif data["joint_names"].tolist() != joint_names:
          raise SystemExit(f"{path.name}: joint_names differ from the first clip")
        chunks.append(data[field])
        if field == "joint_pos":
          names.append(path.stem)
          lengths.append(data[field].shape[0])
    merged = np.concatenate(chunks, axis=0)
    np.save(packed_dir / f"{field}.npy", merged)
    print(f"  {field:16s} {str(merged.shape):>16s} {merged.dtype}")
  np.save(packed_dir / "motion_ends.npy", np.cumsum(np.array(lengths, dtype=np.int64)))
  (packed_dir / "joint_names.json").write_text(json.dumps(joint_names), encoding="utf-8")
  (packed_dir / "motion_names.json").write_text(json.dumps(names), encoding="utf-8")
  print(f"packed {len(names)} clips / {int(sum(lengths))} frames -> {packed_dir}")


def main() -> int:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--fps", type=float, default=50.0)
  parser.add_argument("--window", type=float, default=0.3, help="rolling ground window (s)")
  parser.add_argument("--all", action="store_true", help="include non-locomotion clips")
  parser.add_argument("--include", nargs="*", default=None, help="only paths containing one of these")
  parser.add_argument("--limit", type=int, default=0, help="convert at most N clips")
  parser.add_argument("--pack", action="store_true", help="also write the packed directory")
  parser.add_argument(
    "--clean",
    action="store_true",
    help="delete *.npz already in --output first (the dir is generated; stale clips from an "
    "earlier tool version or a renamed clip would otherwise be packed again)",
  )
  parser.add_argument("--packed", type=Path, default=None, help="packed output (default <output>/../packed)")
  args = parser.parse_args()

  sources = sorted(args.source.rglob("*.npz"))
  if not args.all:
    sources = [
      p
      for p in sources
      if not any(part in NON_LOCOMOTION for part in p.relative_to(args.source).parts)
    ]
  if args.include:
    sources = [p for p in sources if any(t in str(p) for t in args.include)]
  if args.limit:
    sources = sources[: args.limit]
  if not sources:
    raise SystemExit("no clips found under " + str(args.source))

  sole = SoleHeights(args.model)
  model = sole.model
  hinge = [
    model.joint(i).name
    for i in range(model.njnt)
    if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  if model.nq != 36 or len(hinge) != 29:
    raise SystemExit(f"model has nq={model.nq}, {len(hinge)} hinges; expected 36 / 29")

  args.output.mkdir(parents=True, exist_ok=True)
  if args.clean:
    stale = sorted(args.output.glob("*.npz"))
    for path in stale:
      path.unlink()
    print(f"cleaned {len(stale)} stale clips from {args.output}")
  print(f"{'clip':50s} {'src':>5s} {'frames':>7s} {'sec':>7s} {'sole0':>7s} {'sole_min':>9s} {'contact%':>9s}")
  total_seconds = 0.0
  for path in sources:
    with np.load(path, allow_pickle=True) as raw:
      qpos = raw["qpos"].astype(np.float64)
      source_fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
      names = [str(n) for n in raw["robot_joint_names"]] if "robot_joint_names" in raw else hinge
    if names != hinge:
      raise SystemExit(f"{path.name}: joint order mismatch\n  clip {names}\n  model {hinge}")
    if qpos.shape[1] != model.nq:
      raise SystemExit(f"{path.name}: qpos width {qpos.shape[1]} != model nq {model.nq}")
    if not np.isfinite(qpos).all():
      raise SystemExit(f"{path.name}: non-finite qpos")

    result = convert_clip(qpos, source_fps, args.fps, sole, hinge, args.window)
    # Report the grounded result: what the controller will actually see.
    grounded = np.column_stack(
      [result["root_pos_w"].astype(np.float64), result["root_quat_w"].astype(np.float64),
       result["joint_pos"].astype(np.float64)]
    )
    after = sole.series(grounded)
    parts = path.relative_to(args.source).parts
    category = parts[0] if len(parts) > 1 else args.source.name
    stem = path.stem.removesuffix("_weichai_f1_29")
    name = f"{category}__{stem}"
    result.update(
      {
        "source": np.array(str(path)),
        "source_fps": np.array([source_fps], dtype=np.float32),
        "source_frames": np.array([qpos.shape[0]], dtype=np.int32),
        "category": np.array(category),
      }
    )
    np.savez_compressed(args.output / f"{name}.npz", **result)
    seconds = (len(result["joint_pos"]) - 1) / args.fps
    total_seconds += seconds
    print(
      f"{name[:50]:50s} {source_fps:5.0f} {len(result['joint_pos']):7d} {seconds:7.2f} "
      f"{after[0]:7.3f} {after.min():9.4f} {100 * (after < 0.01).mean():9.1f}"
    )

  print(f"\n{len(sources)} clips, {total_seconds / 60:.1f} min at {args.fps:g} Hz -> {args.output}")

  packed = args.packed or (args.output.parent / "packed")
  if args.pack:
    print(f"\npacking {args.output} -> {packed}")
    pack(args.output, packed)
  return 0


if __name__ == "__main__":
  sys.exit(main())