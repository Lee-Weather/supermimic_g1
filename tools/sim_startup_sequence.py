#!/usr/bin/env python3
"""Replay the *whole* real-robot startup procedure in MuJoCo.

The deploy controller is an FSM; this script mimics it one-to-one so the ordering, the gains,
the takeover check and the command path can be exercised before touching the robot:

    Passive (kp=0, kd=3, hanging) --[L2 + up]--> FixStand (3 s ramp to entry_pose, hold)
        --[L2 held 2 s, then right]--> SuperMimicVelocity (ONNX policy, 50 Hz)
        --[L2 + B]--> Passive (damping)

Faithful details, taken from the deploy package/FSM config rather than invented:
  * gains: Passive kp=0/kd=3, FixStand kp/kd from ``supermimic_velocity.yaml``, policy state
    kp/kd from ``deploy.yaml``;
  * FixStand target: ``qs[1]`` == ``entry_pose`` (the C++ also overwrites ``qs[0]`` with the
    measured pose at entry, which is what the ramp starts from);
  * takeover check: per-joint distance to ``entry_pose`` must stay under ``max_start_error``;
  * action mapping: ``q_des = default + action_scale[j] * a[j]``, then joint limits and an
    8 rad/s target rate limit (same as ``supermimic::Core::targets``);
  * observation: ``[z, g_b, v_b, w_b, qj, vj]`` + ``[vx, vy, wz]`` exactly like the C++ core.

A gantry is modelled as a one-sided vertical spring on the pelvis (``--gantry``), because the
runbook's first test is always done hanging. ``--no-gantry`` shows what happens without it.

    python tools/sim_startup_sequence.py --out replay_out/startup_sequence.mp4
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_robot_constants as g1  # noqa: E402
from replay_supermimic_mujoco import (  # noqa: E402
    build_model, overlay, place_on_floor, quat_mat,
)

DEFAULT_POLICY_DIR = "deploy/G1_deploy/deploy/robots/g1_29dof/config/policy/supermimic/v1"
DEFAULT_FSM_CONFIG = "deploy/G1_deploy/deploy/robots/g1_29dof/config/supermimic_velocity.yaml"


# 每个轴单独跑一遍（都从完整启动流程开始），避免上一段动作影响下一段的判读
AXIS_PROFILES = {
    # 0.6 m/s 前向巡航
    "x06": [
        (2.0, (0.0, 0.0, 0.0), "(stand)"),
        (2.5, (0.6, 0.0, 0.0), "vx 0 -> 0.60"),
        (6.0, (0.6, 0.0, 0.0), "vx 0.60 cruise"),
        (2.5, (0.0, 0.0, 0.0), "vx 0.60 -> 0"),
        (2.5, (0.0, 0.0, 0.0), "(stopped)"),
    ],
    # 侧移 ±0.2 m/s（部署量程边界）
    "y": [
        (2.0, (0.0, 0.0, 0.0), "(stand)"),
        (1.5, (0.0, 0.2, 0.0), "vy 0 -> +0.20"),
        (2.0, (0.0, 0.2, 0.0), "vy +0.20 hold"),
        (2.5, (0.0, 0.0, 0.0), "vy -> 0 (settle)"),
        (1.5, (0.0, -0.2, 0.0), "vy 0 -> -0.20"),
        (2.0, (0.0, -0.2, 0.0), "vy -0.20 hold"),
        (3.0, (0.0, 0.0, 0.0), "vy -> 0 (settle)"),
        (1.5, (0.0, 0.0, 0.0), "(stand)"),
    ],
    # 转向 ±2.0 rad/s（部署量程边界）
    "z": [
        (2.0, (0.0, 0.0, 0.0), "(stand)"),
        (2.0, (0.0, 0.0, 1.2), "wz 0 -> +1.20"),
        (4.0, (0.0, 0.0, 1.2), "wz +1.20 hold"),
        (2.0, (0.0, 0.0, 0.0), "wz -> 0"),
        (2.0, (0.0, 0.0, 0.0), "(settle)"),
        (2.0, (0.0, 0.0, -1.2), "wz 0 -> -1.20"),
        (4.0, (0.0, 0.0, -1.2), "wz -1.20 hold"),
        (2.0, (0.0, 0.0, 0.0), "wz -> 0"),
        (2.0, (0.0, 0.0, 0.0), "(stand)"),
    ],
}
# 同一件事，但"收杆"更慢（1.0 rad/s 用 4 s 收回），用于验证是不是收太快导致失稳
AXIS_PROFILES["z1slow"] = [
    (2.0, (0.0, 0.0, 0.0), "(stand)"),
    (2.5, (0.0, 0.0, 1.0), "wz 0 -> +1.00"),
    (5.0, (0.0, 0.0, 1.0), "wz +1.00 hold"),
    (4.0, (0.0, 0.0, 0.0), "wz -> 0 (slow, 4 s)"),
    (2.0, (0.0, 0.0, 0.0), "(settle)"),
    (2.5, (0.0, 0.0, -1.0), "wz 0 -> -1.00"),
    (5.0, (0.0, 0.0, -1.0), "wz -1.00 hold"),
    (4.0, (0.0, 0.0, 0.0), "wz -> 0 (slow, 4 s)"),
    (2.0, (0.0, 0.0, 0.0), "(stand)"),
]
AXIS_PROFILES["z1"] = [
    (2.0, (0.0, 0.0, 0.0), "(stand)"),
    (2.0, (0.0, 0.0, 1.0), "wz 0 -> +1.00"),
    (5.0, (0.0, 0.0, 1.0), "wz +1.00 hold"),
    (2.0, (0.0, 0.0, 0.0), "wz -> 0"),
    (2.0, (0.0, 0.0, 0.0), "(settle)"),
    (2.0, (0.0, 0.0, -1.0), "wz 0 -> -1.00"),
    (5.0, (0.0, 0.0, -1.0), "wz -1.00 hold"),
    (2.0, (0.0, 0.0, 0.0), "wz -> 0"),
    (2.0, (0.0, 0.0, 0.0), "(stand)"),
]
AXIS_PROFILES["axes"] = (AXIS_PROFILES["x06"][:5]
                         + [(1.0, (0.0, 0.0, 0.0), "(stopped)")]
                         + AXIS_PROFILES["y"][1:]
                         + AXIS_PROFILES["z"][1:])


@dataclass
class Event:
  t: float
  keys: str
  state: str
  note: str = ""


@dataclass
class Timeline:
  events: list[Event] = field(default_factory=list)
  log: list[str] = field(default_factory=list)

  def at(self, t: float, keys: str, state: str, note: str = "") -> None:
    self.events.append(Event(t, keys, state, note))
    self.log.append(f"t={t:5.2f}s  {keys:<16} -> {state:<18} {note}")

  def state_at(self, t: float) -> tuple[str, str]:
    current = Event(0.0, "", "Passive")
    for e in self.events:
      if e.t <= t + 1e-9:
        current = e
      else:
        break
    return current.state, current.keys


def set_gains(model: mujoco.MjModel, kp: np.ndarray, kd: np.ndarray) -> None:
  """Rewrite the implicit position servos (gainprm/biasprm) without rebuilding the model."""
  model.actuator_gainprm[:, 0] = kp
  model.actuator_biasprm[:, 0] = 0.0
  model.actuator_biasprm[:, 1] = -kp
  model.actuator_biasprm[:, 2] = -kd
  model.actuator_gainprm[:, 1:] = 0.0
  model.actuator_biasprm[:, 3:] = 0.0


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--repo", default=".")
  ap.add_argument("--policy-dir", default=DEFAULT_POLICY_DIR)
  ap.add_argument("--fsm-config", default=DEFAULT_FSM_CONFIG)
  ap.add_argument("--task", default="velocity")
  ap.add_argument("--out", default="replay_out/startup_sequence.mp4")
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--top-speed", type=float, default=0.2,
                  help="peak vx of the gentle profile (the local scene under-tracks, so keep it small)")
  ap.add_argument("--profile", choices=("gentle", "full", "fast", "axes", "x06", "y", "z", "z1", "z1slow"),
                  default="gentle",
                  help="gentle: 0 -> 0.2 -> 0;  full: 0 -> 0.2 -> 0.4 -> 0 (local scene is "
                       "contact-limited, 0.4 m/s is where it starts to stumble)")
  ap.add_argument("--foot-condim", type=int, default=None,
                  help="4 adds torsional/rolling friction (MuJoCo needs condim>=4 to resist "
                       "spin-in-place; the shipped MJCF uses 3)")
  ap.add_argument("--foot-spring", type=float, default=None,
                  help="D) torsional friction for condim=4 foot contacts")
  ap.add_argument("--no-gantry", action="store_true",
                  help="disable the fall-arrest spring (shows the failure mode)")
  ap.add_argument("--no-overlay", action="store_true")
  args = ap.parse_args()

  repo = Path(args.repo).resolve()
  policy_dir = repo / args.policy_dir
  pkg = yaml.safe_load((policy_dir / "params" / "deploy.yaml").read_text(encoding="utf-8"))
  fsm = yaml.safe_load((repo / args.fsm_config).read_text(encoding="utf-8"))["FSM"]
  session = ort.InferenceSession(str((policy_dir / "params" / pkg["policy"][args.task]).resolve()),
                                 providers=["CPUExecutionProvider"])

  kp_policy = np.asarray(pkg["kp"], dtype=float)
  kd_policy = np.asarray(pkg["kd"], dtype=float)
  effort = np.asarray(pkg["effort_limit"], dtype=float)
  default_q = np.asarray(pkg["default_joint_pos"], dtype=float)
  lower = np.asarray(pkg["joint_lower"], dtype=float) + 0.01
  upper = np.asarray(pkg["joint_upper"], dtype=float) - 0.01
  action_scale = np.asarray(pkg["action_scale"], dtype=float)
  entry_pose = np.asarray(pkg["entry_pose"], dtype=float)
  max_start_error = float(pkg["safety"]["max_start_error"])
  max_rate = float(pkg["safety"]["max_target_speed_rad_s"])
  clip = pkg["safety"]["velocity_command_clip"]
  step_dt = float(pkg["step_dt"])

  kp_fix = np.asarray(fsm["FixStand"]["kp"], dtype=float)
  kd_fix = np.asarray(fsm["FixStand"]["kd"], dtype=float)
  ts = [float(v) for v in fsm["FixStand"]["ts"]]
  qs_target = np.asarray(fsm["FixStand"]["qs"][1], dtype=float)
  kp_passive = np.zeros(29)
  kd_passive = np.asarray(fsm["Passive"]["kd"], dtype=float)

  print(f"[sim] policy {policy_dir.name}: obs 71, action_scale "
        f"{sorted({round(float(v), 4) for v in action_scale})}")
  print(f"[sim] entry pose mode = {pkg.get('entry_pose_mode', '?')}, "
        f"max_start_error = {max_start_error} rad, rate limit {max_rate} rad/s")

  model = build_model(repo / g1.G1_XML, kp_policy, kd_policy, effort)
  if args.foot_condim:
    for gi in range(model.ngeom):
      name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
      if "foot" in name and "collision" in name:
        model.geom_condim[gi] = args.foot_condim
        if args.foot_spring is not None:
          model.geom_friction[gi, 2] = args.foot_spring
    print(f"[sim] foot contacts: condim={args.foot_condim}, "
          f"torsional friction={args.foot_spring}")
  data = mujoco.MjData(model)
  substeps = int(round(step_dt / model.opt.timestep))
  body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  if body < 0:
    body = 1
  total_mass = float(model.body_mass.sum())

  # --- start hanging: feet just off the floor, harness takes the weight ---------------
  q0 = entry_pose.copy()
  z_floor = place_on_floor(model, data, q0, 0.78)
  use_gantry = not args.no_gantry
  lift = 0.0 if args.no_gantry else 0.10   # start dangling, lowered during FixStand
  data.qpos[2] = z_floor + lift
  mujoco.mj_forward(model, data)
  gantry_target = z_floor + lift
  takeover_t: float | None = None
  print(f"[sim] start z={data.qpos[2]:.3f} m (feet on floor at {z_floor:.3f}); "
        f"rig={'off (no harness)' if args.no_gantry else 'taut, released at takeover'}")

  def harness_ref(t_now: float) -> float:
    """Pelvis height the rig holds: dangling, then lowered onto the floor."""
    if t_now < 1.0:
      return z_floor + lift
    if t_now < 4.2:
      frac = (t_now - 1.0) / 3.2
      return z_floor + lift + (0.002 - lift) * frac
    return z_floor + 0.002

  # --- scripted operator -------------------------------------------------------------
  tl = Timeline()
  tl.at(0.00, "-", "Passive", "(damping, hanging)")
  tl.at(1.00, "L2+up", "FixStand", "3 s ramp to entry_pose")
  tl.at(4.20, "-", "FixStand", "(hold; feet flat)")
  tl.at(5.80, "L2 (2 s)", "FixStand", "(holding L2)")
  tl.at(7.80, "L2+right", "SuperMimicVelocity", "(takeover)")
  if args.profile == "gentle":
    tl.at(9.80, "stick", "SuperMimicVelocity", "vx 0 -> 0.20")
    tl.at(12.5, "stick", "SuperMimicVelocity", "vx 0.20 hold")
    tl.at(14.8, "stick", "SuperMimicVelocity", "vx 0.20 -> 0")
    tl.at(17.5, "-", "SuperMimicVelocity", "(stand)")
    tl.at(18.5, "L2+B", "Passive", "(abort -> damping)")
    total_t = 20.5
  elif args.profile in AXIS_PROFILES:
    cursor = 7.8
    for duration, target, label in AXIS_PROFILES[args.profile]:
      tl.at(cursor, "stick", "SuperMimicVelocity", label)
      cursor += duration
    tl.at(cursor, "L2+B", "Passive", "(abort -> damping)")
    total_t = cursor + 1.8
  elif args.profile == "fast":
    # 1 m/s -> full stop -> start again (the deploy clip allows up to 1.0 m/s)
    tl.at(9.80, "stick", "SuperMimicVelocity", "vx 0 -> 0.80")
    tl.at(12.30, "stick", "SuperMimicVelocity", "vx 0.80 hold")
    tl.at(17.30, "stick", "SuperMimicVelocity", "vx 0.80 -> 0")
    tl.at(19.80, "stick", "SuperMimicVelocity", "(stopped)")
    tl.at(22.80, "stick", "SuperMimicVelocity", "vx 0 -> 0.80 again")
    tl.at(25.30, "stick", "SuperMimicVelocity", "vx 0.80 hold")
    tl.at(28.30, "stick", "SuperMimicVelocity", "vx 0.80 -> 0")
    tl.at(30.30, "-", "SuperMimicVelocity", "(stopped)")
    tl.at(31.30, "L2+B", "Passive", "(abort -> damping)")
    total_t = 33.0
  else:
    tl.at(10.0, "stick", "SuperMimicVelocity", "vx 0 -> 0.20")
    tl.at(12.5, "stick", "SuperMimicVelocity", "vx 0.20 -> 0.40")
    tl.at(15.0, "stick", "SuperMimicVelocity", "vx 0.40 -> 0")
    tl.at(17.0, "-", "SuperMimicVelocity", "(stand)")
    tl.at(18.0, "L2+B", "Passive", "(abort -> damping)")
    total_t = 20.0

  def command_at(t: float) -> np.ndarray:
    vy = wz = 0.0
    if args.profile in AXIS_PROFILES:
      prev = np.zeros(3)
      cursor = 7.8
      vx = vy = wz = 0.0
      if t < 7.8:
        vx = vy = wz = 0.0
      else:
        for duration, target, _label in AXIS_PROFILES[args.profile]:
          if t < cursor + duration:
            frac = (t - cursor) / max(duration, 1e-6)
            vec = prev + (np.asarray(target) - prev) * frac
            vx, vy, wz = float(vec[0]), float(vec[1]), float(vec[2])
            break
          prev = np.asarray(target, dtype=float)
          cursor += duration
        else:
          vx, vy, wz = 0.0, 0.0, 0.0
    elif args.profile == "fast":
      if t < 9.80:
        vx = 0.0
      elif t < 12.30:
        vx = 0.80 * (t - 9.80) / 2.5
      elif t < 17.30:
        vx = 0.80
      elif t < 19.80:
        vx = 0.80 * (1.0 - (t - 17.30) / 2.5)
      elif t < 22.80:
        vx = 0.0
      elif t < 25.30:
        vx = 0.80 * (t - 22.80) / 2.5
      elif t < 28.30:
        vx = 0.80
      elif t < 30.30:
        vx = 0.80 * (1.0 - (t - 28.30) / 2.0)
      else:
        vx = 0.0
    elif args.profile == "gentle":
      if t < 9.80:
        vx = 0.0
      elif t < 11.8:
        vx = args.top_speed * (t - 9.80) / 2.0
      elif t < 14.8:
        vx = args.top_speed
      elif t < 17.5:
        vx = args.top_speed * (1.0 - (t - 14.8) / 2.7)
      else:
        vx = 0.0
    else:
      if t < 10.0:
        vx = 0.0
      elif t < 12.5:
        vx = 0.20 * (t - 10.0) / 2.5
      elif t < 15.0:
        vx = 0.20 + 0.20 * (t - 12.5) / 2.5
      elif t < 17.0:
        vx = 0.40 * (1.0 - (t - 15.0) / 2.0)
      else:
        vx = 0.0
    return np.array([
        float(np.clip(vx, *clip["vx"])),
        float(np.clip(vy, *clip["vy"])),
        float(np.clip(wz, *clip["wz"])),
    ])

  renderer = mujoco.Renderer(model, args.height, args.width)
  camera = -1
  for i in range(model.ncam):
    if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) == "tracking":
      camera = i

  frames: list[np.ndarray] = []
  rows: list[dict] = []
  state_prev = "Passive"
  set_gains(model, kp_passive, kd_passive)
  fix_enter_q: np.ndarray | None = None
  fix_enter_t = 0.0
  q_des_prev = data.qpos[7:36].copy()
  steps = int(round(total_t / step_dt))
  takeover_report: str | None = None

  for step in range(steps):
    t = step * step_dt
    state, keys = tl.state_at(t)

    if state != state_prev:
      if state == "FixStand":
        fix_enter_q = data.qpos[7:36].copy()
        fix_enter_t = t
        set_gains(model, kp_fix, kd_fix)
        print(f"[fsm] t={t:5.2f}s Passive -> FixStand  (starting joint error to target "
              f"{np.abs(fix_enter_q - qs_target).max():.2f} rad)")
      elif state == "SuperMimicVelocity":
        err = float(np.abs(data.qpos[7:36] - entry_pose).max())
        worst = int(np.argmax(np.abs(data.qpos[7:36] - entry_pose)))
        ok = err <= max_start_error
        takeover_report = (f"takeover check: max joint error {err:.3f} rad at "
                           f"{pkg['joint_names'][worst]} (limit {max_start_error}) -> "
                           f"{'ACCEPT' if ok else 'REJECT'}")
        print(f"[fsm] t={t:5.2f}s FixStand -> SuperMimicVelocity  {takeover_report}")
        if ok:
          set_gains(model, kp_policy, kd_policy)
          q_des_prev = data.qpos[7:36].copy()
          takeover_t = t
        else:
          # same behaviour as the C++ state: refusal means aborting, not retrying
          tl.at(t, "L2+right (rejected)", "Passive", "(entry check failed)")
          set_gains(model, kp_passive, kd_passive)
          state, keys = "Passive", "L2+right (rejected)"
      else:  # Passive
        set_gains(model, kp_passive, kd_passive)
        print(f"[fsm] t={t:5.2f}s {state_prev} -> Passive (damping)")
      state_prev = state

    cmd = command_at(t)

    rot = quat_mat(data.qpos[3:7])
    v_b = rot.T @ data.qvel[0:3]
    w_b = data.qvel[3:6]
    g_b = rot.T @ np.array([0.0, 0.0, -1.0])

    if state == "SuperMimicVelocity":
      rep = np.concatenate([[data.qpos[2]], g_b, v_b, w_b,
                            data.qpos[7:36], data.qvel[6:35]]).astype(np.float32)
      obs = np.concatenate([cmd.astype(np.float32), rep])[None, :]
      action = session.run(["actions"], {"obs": obs})[0][0]
      target = default_q + action_scale * action
      # same guards as supermimic::Core::targets
      step_limit = max_rate * step_dt
      target = np.clip(target, q_des_prev - step_limit, q_des_prev + step_limit)
      target = np.clip(target, lower, upper)
      q_des_prev = target
    elif state == "FixStand":
      frac = min(1.0, max(0.0, (t - fix_enter_t) / (ts[1] - ts[0])))
      target = (1.0 - frac) * fix_enter_q + frac * qs_target
      q_des_prev = target
    else:
      target = data.qpos[7:36].copy()

    data.ctrl[:] = target

    if use_gantry and takeover_t is None:
      # taut rig: hold the pelvis at the commanded height, upright, yaw free
      data.qpos[0] = 0.0
      data.qpos[1] = 0.0
      data.qpos[2] = harness_ref(t)
      data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
      data.qvel[0:6] = 0.0
      data.xfrc_applied[body, :] = 0.0
    else:
      data.xfrc_applied[body, :] = 0.0

    for _ in range(substeps):
      mujoco.mj_step(model, data)

    tilt = float(np.degrees(np.arccos(np.clip(
        1 - 2 * (data.qpos[4] ** 2 + data.qpos[5] ** 2), -1.0, 1.0))))
    yaw = float(np.degrees(np.arctan2(2 * (data.qpos[3] * data.qpos[6]
                                          + data.qpos[4] * data.qpos[5]),
                                      1 - 2 * (data.qpos[5] ** 2 + data.qpos[6] ** 2))))
    rows.append({"t": f"{t:.2f}", "state": state, "keys": keys,
                 "cmd_vx": f"{cmd[0]:+.2f}", "cmd_vy": f"{cmd[1]:+.2f}",
                 "cmd_wz": f"{cmd[2]:+.2f}",
                 "act_vx": f"{v_b[0]:+.2f}", "act_vy": f"{v_b[1]:+.2f}",
                 "act_wz": f"{w_b[2]:+.2f}",
                 "x": f"{data.qpos[0]:+.2f}", "y": f"{data.qpos[1]:+.2f}",
                 "yaw_deg": f"{yaw:+.1f}",
                 "z": f"{data.qpos[2]:.3f}", "tilt_deg": f"{tilt:.1f}"})

    renderer.update_scene(data, camera=camera)
    frame = renderer.render()
    if not args.no_overlay:
      frame = overlay(frame, [
        f"{state}   [{keys}]",
        f"CMD {cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}   "
        f"ACT {v_b[0]:+.2f},{v_b[1]:+.2f},{w_b[2]:+.2f}",
        f"t {t:5.1f}s   z {data.qpos[2]:.2f} m   tilt {tilt:4.1f} deg",
      ])
    frames.append(frame)

  renderer.close()

  out = repo / args.out
  out.parent.mkdir(parents=True, exist_ok=True)
  import imageio.v2 as imageio
  imageio.mimwrite(str(out), frames, fps=int(round(1.0 / step_dt)), macro_block_size=1)
  csv_path = out.with_name(out.stem + "_states.csv")
  with csv_path.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

  print()
  for line in tl.log:
    print("[operator] " + line)
  if takeover_report:
    print("[sim] " + takeover_report)
  print(f"\n[sim] wrote {out} ({len(frames)} frames = {len(frames) * step_dt:.1f} s)")
  print(f"[sim] state log {csv_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())