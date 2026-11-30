"""Build the mjlab asset for the Weichai F1-29 humanoid from the vendor MJCF.

The vendor model (``weichai_f1_29.xml`` from the F1/UMR asset drop) is a MuJoCo
export of ``f1_29dof.urdf`` aimed at torque control: it ships 29 ``<motor>``
actuators, bare joint damping, no ``<option>`` and only a gyro/accelerometer
pair. mjlab builds its own position actuators in Python (see ``f1_constants.py``)
and reads ``imu_lin_vel``/``imu_ang_vel`` builtin sensors, so the copy that goes
into ``asset_zoo`` must differ in exactly four ways:

1. drop the ``<actuator>`` block -- mjlab appends one ``<position>`` per joint;
   leaving the motors in place would double the actuator count;
2. strip ``damping=`` from the hinge joints -- the passive damper would stack on
   top of the PD ``kv`` given by ``BuiltinPositionActuatorCfg`` (``frictionloss``
   is kept: it is Coulomb friction, which PD does not model);
3. expose ``imu_ang_vel`` (renamed gyro) and ``imu_lin_vel`` (added velocimeter);
4. add ``left_foot``/``right_foot`` sites on the sole, measured from the ankle
   roll collision mesh, for grounding checks and future deployment odometry.

Meshes are copied next to the XML (``xmls/assets/{visual,collision}``) because the
vendor visual and collision directories reuse the same file names.

Run from the workspace root:

    python tools/build_f1_mjlab_asset.py            # writes the asset tree
    python tools/build_f1_mjlab_asset.py --check    # verify without writing
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

VENDOR_ROOT = Path(r"E:/X1/F1_ase_h/F1_ase/ase/data/assets/f1")
VENDOR_XML = VENDOR_ROOT / "mjcf/weichai_f1_29.xml"
VENDOR_MESH = VENDOR_ROOT / "meshes/mjcf_simplified"

OUT_ROOT = (
  Path(__file__).resolve().parents[1]
  / "mjlab_research/src/mjlab/asset_zoo/robots/weichai_f1_29/xmls"
)
OUT_XML = OUT_ROOT / "f1_29.xml"

# Sole sites, in the ankle-roll body frame. Measured at build time from the
# collision mesh; these fallbacks are only used by --check.
FOOT_BODIES = {
  "left_foot": "left_ankle_roll_link",
  "right_foot": "right_ankle_roll_link",
}


def _joint_line_rewrite(text: str) -> str:
  """Strip passive ``damping`` from hinge joints, keep everything else."""
  out: list[str] = []
  for line in text.splitlines(keepends=True):
    if "<joint " in line:
      line = re.sub(r'\s+damping="[^"]*"', "", line)
    out.append(line)
  return "".join(out)


def _drop_actuators(text: str) -> str:
  new, n = re.subn(r"\n[ \t]*<actuator>.*?</actuator>", "", text, flags=re.S)
  if n != 1:
    raise SystemExit(f"expected exactly one <actuator> block, found {n}")
  return new


def _rewrite_sensors(text: str) -> str:
  block = (
    "  <sensor>\n"
    '    <gyro name="imu_ang_vel" site="imu" />\n'
    '    <velocimeter name="imu_lin_vel" site="imu" />\n'
    '    <accelerometer name="imu_accelerometer" site="imu" />\n'
    "  </sensor>"
  )
  new, n = re.subn(r"<sensor>.*?</sensor>", block, text, flags=re.S)
  if n != 1:
    raise SystemExit(f"expected exactly one <sensor> block, found {n}")
  return new


def _rewrite_mesh_paths(text: str) -> str:
  for kind in ("visual", "collision"):
    text, n = re.subn(
      rf'file="\.\./meshes/mjcf_simplified/{kind}/([^"]+)"',
      rf'file="{kind}/\1"',
      text,
    )
    if n == 0:
      raise SystemExit(f"no {kind} mesh references rewritten")
  text, n = re.subn(r'meshdir="\."', 'meshdir="assets"', text)
  if n != 1:
    raise SystemExit(f"expected one meshdir attribute, found {n}")
  return text


def _foot_site_positions() -> dict[str, tuple[float, float, float]]:
  """Lowest sole point of each ankle-roll collision mesh, in its body frame."""
  model = mujoco.MjModel.from_xml_path(str(VENDOR_XML))
  data = mujoco.MjData(model)
  data.qpos[:] = 0.0
  data.qpos[3] = 1.0  # identity quaternion for the free root
  mujoco.mj_forward(model, data)

  positions: dict[str, tuple[float, float, float]] = {}
  for site, body_name in FOOT_BODIES.items():
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    geom_id = mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}_collision_0"
    )
    if body_id < 0 or geom_id < 0:
      raise SystemExit(f"missing body or collision geom for {body_name}")
    mesh_id = model.geom_dataid[geom_id]
    adr, num = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    verts = model.mesh_vert[adr : adr + num]
    world = verts @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]
    local = (world - data.xpos[body_id]) @ data.xmat[body_id].reshape(3, 3)
    sole = local[np.abs(local[:, 2] - local[:, 2].min()) < 2e-3]
    x, y = float(sole[:, 0].mean()), float(sole[:, 1].mean())
    z = float(local[:, 2].min())
    positions[site] = (round(x, 5), round(y, 5), round(z, 5))
  return positions


def _add_foot_sites(text: str, positions: dict[str, tuple[float, float, float]]) -> str:
  for site, body_name in FOOT_BODIES.items():
    anchor = f'<geom name="{body_name}_collision_0"'
    lines = text.splitlines(keepends=True)
    hit = None
    for i, line in enumerate(lines):
      if anchor in line:
        hit = i
        break
    if hit is None:
      raise SystemExit(f"no collision geom line for {body_name}")
    x, y, z = positions[site]
    indent = lines[hit][: len(lines[hit]) - len(lines[hit].lstrip())]
    site_line = (
      f'{indent}<site name="{site}" pos="{x} {y} {z}" '
      'size="0.01" rgba="1 0 0 1" />\n'
    )
    lines.insert(hit + 1, site_line)
    text = "".join(lines)
  return text


def build_text() -> tuple[str, dict[str, tuple[float, float, float]]]:
  text = VENDOR_XML.read_text(encoding="utf-8")
  positions = _foot_site_positions()
  text = _drop_actuators(text)
  text = _rewrite_sensors(text)
  text = _rewrite_mesh_paths(text)
  text = _joint_line_rewrite(text)
  text = _add_foot_sites(text, positions)
  return text, positions


def copy_meshes(dest_root: Path) -> int:
  count = 0
  for kind in ("visual", "collision"):
    src = VENDOR_MESH / kind
    dst = dest_root / "assets" / kind
    dst.mkdir(parents=True, exist_ok=True)
    for stl in sorted(src.glob("*.stl")):
      shutil.copy2(stl, dst / stl.name)
      count += 1
  return count


def verify(xml_path: Path) -> None:
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  joint_names = [
    model.joint(i).name
    for i in range(model.njnt)
    if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  sensors = {
    model.sensor(i).name: model.sensor_type[i] for i in range(model.nsensor)
  }
  sites = {model.site(i).name for i in range(model.nsite)}
  print(f"  nq={model.nq} nv={model.nv} nu={model.nu} njnt={model.njnt} "
        f"nbody={model.nbody} ngeom={model.ngeom} nsensor={model.nsensor}")
  print(f"  joints={len(joint_names)} first={joint_names[0]} last={joint_names[-1]}")
  print(f"  sensors={sorted(sensors)}")
  print(f"  foot sites={sorted(s for s in sites if s.endswith('_foot'))}")
  problems = []
  if model.nq != 36:
    problems.append(f"nq={model.nq}, expected 36 (7 + 29)")
  if model.nu != 0:
    problems.append(f"nu={model.nu}, expected 0 (actuators built in Python)")
  if len(joint_names) != 29:
    problems.append(f"{len(joint_names)} hinges, expected 29")
  for name in ("imu_ang_vel", "imu_lin_vel"):
    if name not in sensors:
      problems.append(f"missing sensor {name}")
  for name in FOOT_BODIES:
    if name not in sites:
      problems.append(f"missing site {name}")
  damped: list[str] = []
  for dof in range(model.nv):
    if model.dof_damping[dof] > 0:
      body = model.body(model.jnt_bodyid[model.dof_jntid[dof]]).name
      damped.append(f"{body}({model.dof_damping[dof]:g})")
  if damped:
    problems.append(f"passive joint damping still present: {damped[:4]}")
  if problems:
    print("  [FAIL] " + "; ".join(problems))
    raise SystemExit(1)
  print("  [PASS] asset is mjlab-ready")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--check", action="store_true", help="only verify an existing build")
  args = parser.parse_args()

  if args.check:
    if not OUT_XML.exists():
      raise SystemExit(f"missing {OUT_XML}; run without --check first")
    print(f"verifying {OUT_XML}")
    verify(OUT_XML)
    return

  text, positions = build_text()
  OUT_ROOT.mkdir(parents=True, exist_ok=True)
  OUT_XML.write_text(text, encoding="utf-8")
  copied = copy_meshes(OUT_ROOT)
  print(f"wrote {OUT_XML}")
  print(f"copied {copied} STL files into {OUT_ROOT / 'assets'}")
  for site, pos in positions.items():
    print(f"  {site:10s} pos={pos} (in {FOOT_BODIES[site]} frame)")
  verify(OUT_XML)


if __name__ == "__main__":
  sys.exit(main())