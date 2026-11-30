#!/usr/bin/env python3
"""Pre-flight check for a SuperMimic deploy package (no torch, no yaml, no onnxruntime).

    python3 tools/check_supermimic_package.py <package-dir>

Checks, in order:
  1. ``manifest.json`` / ``params/deploy.yaml`` / ``exported/policy.onnx`` exist;
  2. both files match the sha256 recorded in the manifest (catches a half-copied package);
  3. the YAML text contains the fields the C++ loader requires (format, dims, clip,
     training_ranges, entry_pose, kinematics chains, identity sdk_indices);
  4. the deploy velocity clip is still inside the trained envelope.

Exit code 0 = ready to run, 1 = something would abort at load time.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

EXPECTED_FORMAT = "supermimic_g1_gencoord_v1"


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(path: Path) -> str:
  """Line-ending independent hash (CRLF checkout vs LF checkout must agree)."""
  return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def text_matches(path: Path, expected: str) -> bool:
  return expected in (sha256_text(path), sha256(path))


NUM = r"([-0-9.eE+]+)"
KEY_INDENT = r"\n(\s*){}:"


def _pair_after(text: str, block_start: int, axis: str) -> tuple[float, float] | None:
  """Read ``axis:`` followed by either ``[lo, hi]`` or a two-item block sequence."""
  head = re.compile(rf"[ \t]*{axis}:[ \t]*(.*)\n").search(text, block_start)
  if not head:
    return None
  indent = len(head.group(0)) - len(head.group(0).lstrip())
  inline = head.group(1).strip()
  flow = re.fullmatch(rf"\[{NUM},\s*{NUM}\]", inline)
  if flow:
    return float(flow.group(1)), float(flow.group(2))
  rest = text[head.end():]
  items = []
  for line in rest.splitlines():
    if not line.strip():
      continue
    line_indent = len(line) - len(line.lstrip())
    # yaml-cpp writes block sequences at the same indent as their key, so require >=
    if line_indent < indent:
      break
    if re.fullmatch(r"[A-Za-z_]+:.*", line.strip()):
      break
    value = line.strip().lstrip("-").strip()
    if not re.fullmatch(NUM, value):
      break
    items.append(float(value))
    if len(items) == 2:
      break
  if len(items) == 2:
    return items[0], items[1]
  return None


def collect_clip(text: str, axis: str) -> tuple[float, float]:
  anchor = text.find("velocity_command_clip:")
  if anchor < 0:
    raise SystemExit("[FAIL] safety.velocity_command_clip missing from deploy.yaml")
  pair = _pair_after(text, anchor, axis)
  if pair is None:
    raise SystemExit(f"[FAIL] clip for {axis} unreadable")
  return pair


def ranges(text: str, axis: str) -> tuple[float, float]:
  anchor = text.find("training_ranges:")
  if anchor < 0:
    raise SystemExit("[FAIL] training_ranges missing from deploy.yaml")
  pair = _pair_after(text, anchor, axis)
  if pair is None:
    raise SystemExit(f"[FAIL] training range for {axis} unreadable")
  return pair


def sequence_after(text: str, key: str) -> list[float]:
  """Read the numeric block sequence that follows ``key:`` (yaml-cpp layout)."""
  head = re.compile(rf"[ \t]*{key}:[ \t]*\n").search(text)
  if not head:
    return []
  base = len(head.group(0)) - len(head.group(0).lstrip())
  values: list[float] = []
  for line in text[head.end():].splitlines():
    if not line.strip():
      continue
    indent = len(line) - len(line.lstrip())
    if indent < base:
      break
    stripped = line.strip()
    if re.fullmatch(r"[A-Za-z_]+:.*", stripped):
      break
    m = re.fullmatch(r"-\s*" + NUM, stripped)
    if not m:
      break
    values.append(float(m.group(1)))
  return values


def main() -> int:
  if len(sys.argv) < 2:
    print(__doc__)
    return 2
  pkg = Path(sys.argv[1])
  manifest_path = pkg / "params" / "manifest.json"
  deploy_path = pkg / "params" / "deploy.yaml"
  onnx_path = pkg / "exported" / "policy.onnx"

  problems: list[str] = []
  for path in (manifest_path, deploy_path, onnx_path):
    if not path.is_file():
      problems.append(f"missing {path}")
  if problems:
    print("\n".join(f"[FAIL] {p}" for p in problems))
    return 1

  manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
  text = deploy_path.read_text(encoding="utf-8-sig")

  checks: list[tuple[str, bool, str]] = []
  checks.append(("policy sha256", sha256(onnx_path) ==
                 manifest["tasks"][0]["policy_sha256"], manifest["tasks"][0]["policy_sha256"][:12]))
  checks.append(("deploy.yaml sha256", text_matches(deploy_path,
                                                  manifest["deploy_yaml_sha256"]),
                 manifest["deploy_yaml_sha256"][:12] + " (line-ending independent)"))
  checks.append(("format tag", f"format: {EXPECTED_FORMAT}" in text, EXPECTED_FORMAT))
  checks.append(("obs dim 71", "velocity: 71" in text, "velocity: 71"))
  checks.append(("goal dim 3", "velocity: 3" in text, "velocity: 3"))
  checks.append(("rep dim 68", "rep_state_dim: 68" in text, "rep_state_dim: 68"))
  mode = re.search(r"action_scale_mode:\s*(\S+)", text)
  checks.append(("action_scale_mode per_joint",
                 bool(mode) and mode.group(1) == "per_joint",
                 mode.group(1) if mode else "missing"))
  scale = sequence_after(text, "action_scale")
  kp = sequence_after(text, "kp")
  effort = sequence_after(text, "effort_limit")
  if len(scale) == 29 and len(kp) == 29 and len(effort) == 29:
    expected = [0.25 * e / k for e, k in zip(effort, kp)]
    worst = max(abs(a - b) for a, b in zip(scale, expected))
    checks.append(("action_scale == 0.25*effort/kp", worst < 1e-3, f"max diff {worst:.1e}"))
  else:
    checks.append(("action_scale == 0.25*effort/kp", False,
                   f"scale {len(scale)} / kp {len(kp)} / effort {len(effort)} entries"))
  entry = sequence_after(text, "entry_pose")
  checks.append(("entry_pose (29 joints)", len(entry) == 29 and all(-3.0 < v < 3.0 for v in entry),
                 f"{len(entry)} values"))
  ids = [int(v) for v in sequence_after(text, "sdk_indices")]
  checks.append(("identity sdk_indices", ids == list(range(29)), f"{len(ids)} entries"))
  for chain in ("torso", "left_foot", "right_foot"):
    present = re.search(rf"^\s*{chain}:", text, re.M) is not None
    has_motor = re.search(rf"^\s*{chain}:\s*\n\s*-?\s*motor_index:", text, re.M) is not None
    checks.append((f"kinematics {chain}", present and has_motor, "present" if present else "missing"))

  for axis in ("vx", "vy", "wz"):
    lo, hi = collect_clip(text, axis)
    t_lo, t_hi = ranges(text, axis)
    inside = lo >= t_lo and hi <= t_hi
    checks.append((f"clip {axis} inside trained range", inside,
                   f"clip [{lo}, {hi}] vs trained [{t_lo}, {t_hi}]"))

  width = max(len(name) for name, _, _ in checks)
  for name, ok, detail in checks:
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
  failed = [name for name, ok, _ in checks if not ok]
  print()
  if failed:
    print(f"[FAIL] {len(failed)} check(s) failed: {', '.join(failed)}")
    return 1
  print(f"[PASS] package OK for the C++ loader "
        f"(onnx {onnx_path.stat().st_size / 1e6:.1f} MB, parity "
        f"{manifest['tasks'][0]['parity_max_abs_err']:.1e})")
  return 0


if __name__ == "__main__":
  sys.exit(main())