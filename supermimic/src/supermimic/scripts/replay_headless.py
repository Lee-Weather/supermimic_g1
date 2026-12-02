"""Headless replay of a SuperMimic actor, recording mp4 segments on a cloud pod.

Why this exists: ``scripts/play.py`` downloads weights from a wandb run and opens a GUI
viewer, neither of which works on a pod (it is built with ``WANDB_MODE=offline`` and has no
display). This script loads the local ``world_model.pt`` / ``actor.pt`` and renders offscreen
with EGL, so a cloud task can produce reviewable videos plus a metrics CSV.

Usage (inside the venv, after cloud/bootstrap.sh):

    MUJOCO_GL=egl python -u supermimic/src/supermimic/scripts/replay_headless.py \
      --model-dir models/g1_walk_velocity_30k_20261126 \
      --task motion --motion-file datasets/walk_only/packed \
      --clips 3 --steps 500 --out-dir replay_out

    # velocity: one segment per command in --velocity-script "vx,vy,wz;..."
    ... --task velocity --velocity-script "0.0,0,0;0.3,0,0;0.8,0,0;0.3,0,1.0"
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mjlab.tasks  # noqa: F401,E402
import supermimic.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.utils.torch import configure_torch_backends  # noqa: E402

from supermimic.runners.supermimic_runner import (  # noqa: E402
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.scripts.viewers import SuperMimicViewerMixin  # noqa: E402
from supermimic.tasks.task_spec import build_actor_obs_td  # noqa: E402


class HeadlessReplay(SuperMimicViewerMixin):
  """The mixin's ground-truth rollout loop, minus any GUI, plus video capture."""

  def __init__(self, env, policy) -> None:
    self.env = env
    self.policy = policy
    self._gt_history: torch.Tensor | None = None
    self.compare_torch = False
    self.reset_count = 0
    self.compare_max = 0.0
    self.compare_last = 0.0

  def _step_once(self):
    obs = self.env.get_observations()
    curr_gt_states, curr_goals = obs["full_state"], obs["goal"]

    if self.curr_wm_aux is None:
      self.curr_wm_aux = self.representation.extract_aux_state(curr_gt_states)
      self.curr_pred_rep_state = self.representation.represent(curr_gt_states)
      self.sim_ctx = self.sim_context.read(self.env.unwrapped)
      self._gt_history = None
    if self.last_actions is None:
      self.last_actions = torch.zeros(
        (curr_gt_states.shape[0], self.dynamics.num_actions),
        device=curr_gt_states.device,
      )

    gt_aux = self.representation.extract_aux_state(curr_gt_states)
    actor_goal = self._build_actor_goal(curr_goals, gt_aux)
    gt_rep_state = self.representation.represent(curr_gt_states)
    proprio = self.representation.actor_obs_mode == "proprio"
    sensor = self.representation.compute_actor_sensor(
      gt_rep_state,
      self.sim_ctx,
      sim_actor_obs=obs["actor"] if proprio else None,
    )
    self._gt_history = self._advance_history(self._gt_history, sensor)
    actor_obs = build_actor_obs_td({self.current_task: actor_goal}, self._gt_history)
    actions = self.policy(actor_obs)

    _, _, dones, _ = self.env.step(actions)
    self.last_actions = actions.clone().detach()
    if bool(torch.any(dones)):
      self.reset_env_supermimic()
      self._gt_history = None
    return actor_goal, actions


  def deploy_rep_state(self) -> "np.ndarray":
    """``[z, g_b, v_b, w_b, qj, vj]`` built the way ``supermimic/core.h`` builds it.

    Uses the env's ground-truth robot state (pelvis pose/velocity + joint encoders), so it
    exercises the deploy math rather than the training-time representation modules.
    """
    mcmd = self.env.unwrapped.command_manager.get_term("motion")
    quat = mcmd.robot_anchor_quat_w[0]
    world_down = torch.zeros(3, device=quat.device)
    world_down[2] = -1.0
    g_b = _quat_rot_inv(quat, world_down)
    v_b = _quat_rot_inv(quat, mcmd.robot_anchor_lin_vel_w[0])
    w_b = _quat_rot_inv(quat, mcmd.robot_anchor_ang_vel_w[0])
    return np.concatenate([
      [float(mcmd.robot_anchor_pos_w[0, 2])],
      g_b.cpu().numpy(),
      v_b.cpu().numpy(),
      w_b.cpu().numpy(),
      mcmd.robot_joint_pos[0].cpu().numpy(),
      mcmd.robot_joint_vel[0].cpu().numpy(),
    ]).astype(np.float32)

  def torch_action_for(self, cmd, rep: "np.ndarray") -> "np.ndarray":
    """Action from the training-time actor for the same deploy inputs."""
    device = self.env.unwrapped.device
    goal = torch.as_tensor(np.asarray(cmd, dtype=np.float32), device=device)[None]
    history = torch.as_tensor(rep, dtype=torch.float32, device=device)[None, None]
    actor_obs = build_actor_obs_td({self.current_task: goal}, history)
    with torch.no_grad():
      return self.policy(actor_obs)[0].cpu().numpy()

  def deploy_step(self, session, cmd) -> "np.ndarray":
    """One 20 ms control step driven by the exported ONNX policy.

    ``cmd`` goes in unmodified; the package clip lives on the C++ side, so a limit test has
    to bypass it explicitly (``--deploy-no-clip``).
    """
    rep = self.deploy_rep_state()
    obs = np.concatenate([np.asarray(cmd, dtype=np.float32), rep])[None, :]
    action = session.run(["actions"], {"obs": obs})[0][0]
    if self.compare_torch:
      reference = self.torch_action_for(cmd, rep)
      diff = float(np.abs(action - reference).max())
      self.compare_max = max(self.compare_max, diff)
      self.compare_last = diff
    actions = torch.as_tensor(
      action, dtype=torch.float32, device=self.env.unwrapped.device
    )[None]
    _, _, dones, _ = self.env.step(actions)
    if bool(torch.any(dones)):
      self.reset_count += 1
      self.reset_env_supermimic()
    return actions


def _quat_rot_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """Rotate a world vector into the body frame (inverse rotation, wxyz quat)."""
  w, x, y, z = q[0], q[1], q[2], q[3]
  tmp = 2.0 * torch.stack([
    y * v[2] - z * v[1],
    z * v[0] - x * v[2],
    x * v[1] - y * v[0],
  ])
  return v - w * tmp + torch.stack([
    y * tmp[2] - z * tmp[1],
    z * tmp[0] - x * tmp[2],
    x * tmp[1] - y * tmp[0],
  ])


def _text_strip(lines: list[str], scale: int = 2):
  """Render lines into a small mask, then upscale so the bitmap font is readable."""
  from PIL import Image, ImageDraw, ImageFont

  font = ImageFont.load_default()
  probe = ImageDraw.Draw(Image.new("L", (1, 1)))
  metas = []
  for line in lines:
    box = probe.textbbox((0, 0), line, font=font)
    metas.append((line, box[2] - box[0], box[3] - box[1]))
  width = max(m[1] for m in metas) + 6
  height = sum(m[2] + 5 for m in metas) + 3
  strip = Image.new("L", (width, height), 0)
  draw = ImageDraw.Draw(strip)
  y = 2
  for line, _, hh in metas:
    draw.text((3, y), line, fill=255, font=font)
    y += hh + 5
  return strip.resize((width * scale, height * scale), Image.NEAREST)


def _draw_overlay(frame: np.ndarray, lines: list[str], scale: int = 2) -> np.ndarray:
  """Blit a dark banner with white text into the top-left of the frame."""
  try:
    mask = np.asarray(_text_strip(lines, scale), dtype=np.float32) / 255.0
  except Exception as exc:  # pillow missing or font problem: keep the video, lose the text
    print(f"[replay] overlay skipped: {exc}", flush=True)
    return frame
  h, w = mask.shape
  region = frame[:h, :w].astype(np.float32)
  shaded = region * 0.25
  frame[:h, :w] = np.where(mask[..., None] > 0.5, 235.0, shaded).astype(np.uint8)
  return frame


def _render(env) -> np.ndarray | None:
  frame = env.unwrapped.render()
  if frame is None:
    return None
  return np.asarray(frame, dtype=np.uint8)


def parse_velocity_script(text: str) -> list[tuple[float, float, float]]:
  # ':' is the shell-safe separator; ';' is accepted for local use but is stripped by shells.
  out = []
  for chunk in text.replace(";", ":").split(":"):
    chunk = chunk.strip()
    if not chunk:
      continue
    parts = [float(p) for p in chunk.split(",")]
    if len(parts) != 3:
      raise ValueError(f"velocity item must be 'vx,vy,wz': {chunk!r}")
    out.append((parts[0], parts[1], parts[2]))
  return out or [(0.0, 0.0, 0.0)]


def parse_ramp(text: str) -> list[tuple[int, tuple[float, float, float]]]:
  """'100@0,0,0:150@1.1,0,0' -> [(100, (0,0,0)), (150, (1.1,0,0))]."""
  phases: list[tuple[int, tuple[float, float, float]]] = []
  for tok in text.split(":"):
    tok = tok.strip()
    if not tok:
      continue
    steps_txt, vals_txt = tok.split("@", 1)
    vals = [float(v) for v in vals_txt.split(",")]
    if len(vals) != 3:
      raise ValueError(f"ramp phase must be '<steps>@vx,vy,wz': {tok!r}")
    phases.append((int(steps_txt), (vals[0], vals[1], vals[2])))
  return phases


def run_ramp(env, player, args, out_dir, mediapy) -> int:
  import csv as _csv
  import shutil as _shutil

  phases = parse_ramp(args.velocity_ramp)
  env.reset()
  player.reset_env_supermimic()
  player._gt_history = None

  mcmd = env.unwrapped.command_manager.get_term("motion")
  frames: list[np.ndarray] = []
  phase_rows: list[dict] = []
  prev = (0.0, 0.0, 0.0)

  p_idx_steps = 0
  for p_idx, (steps, target) in enumerate(phases):
    positions = []
    for i in range(steps):
      # linear ramp from the previous phase target to this one
      frac = (i + 1) / steps
      cmd = tuple(prev[j] + (target[j] - prev[j]) * frac for j in range(3))
      for axis in range(3):
        player.set_raw_goal(player.current_task, axis, cmd[axis])
      _, _ = player._step_once()
      frame = _render(env)
      if frame is not None:
        if args.overlay:
          lin_b = _quat_rot_inv(mcmd.robot_anchor_quat_w[0], mcmd.robot_anchor_lin_vel_w[0])
          ang_b = _quat_rot_inv(mcmd.robot_anchor_quat_w[0], mcmd.robot_anchor_ang_vel_w[0])
          elapsed = (p_idx_steps + i + 1) / 50.0
          frame = _draw_overlay(frame, [
            f"CMD  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}",
            f"ACT  vx {float(lin_b[0]):+.2f}  vy {float(lin_b[1]):+.2f}  "
            f"wz {float(ang_b[2]):+.2f}",
            f"phase {p_idx + 1}/{len(phases)}   t {elapsed:5.1f}s",
          ])
        frames.append(frame)
      positions.append(mcmd.robot_anchor_pos_w[0, :2].detach().cpu().numpy())

    arr = np.stack(positions)
    deltas = np.linalg.norm(np.diff(arr, axis=0), axis=1) if len(arr) > 1 else np.zeros(1)
    duration = max((len(arr) - 1) * 0.02, 1e-6)
    mean_speed = float(deltas.sum() / duration)
    displacement = float(np.linalg.norm(arr[-1] - arr[0])) if len(arr) > 1 else 0.0
    cmd_txt = f"{target[0]:+.2f},{target[1]:+.2f},{target[2]:+.2f}"
    print(
      f"[replay] phase{p_idx:02d} cmd_target={cmd_txt} steps={steps} "
      f"mean_speed={mean_speed:.3f} m/s disp={displacement:.2f} m",
      flush=True,
    )
    phase_rows.append({"phase": p_idx, "steps": steps, "cmd_target": cmd_txt,
                       "mean_speed_mps": f"{mean_speed:.3f}",
                       "displacement_m": f"{displacement:.2f}"})
    p_idx_steps += steps
    prev = target

  video = out_dir / "joystick_sweep.mp4"
  if frames:
    mediapy.write_video(str(video), frames, fps=50)
    _shutil.copy2(video, out_dir / "joystick_sweep_mp4.pt")
    mediapy.write_image(str(out_dir / "joystick_sweep_mid.png"), frames[len(frames) // 2])
    _shutil.copy2(out_dir / "joystick_sweep_mid.png", out_dir / "joystick_sweep_mid_png.pt")
    print(f"[replay] wrote {video} ({len(frames)} frames = {len(frames)/50:.1f}s)", flush=True)

  with (out_dir / "joystick_sweep_phases.csv").open("w", newline="", encoding="utf-8") as fh:
    w = _csv.DictWriter(fh, fieldnames=list(phase_rows[0]))
    w.writeheader()
    w.writerows(phase_rows)
  print("[replay] ramp done", flush=True)
  return 0


def _ramp_list(args) -> list[tuple[str, str]]:
  """``name=ramp;name=ramp`` -> ordered list; falls back to a single unnamed ramp."""
  if not args.deploy_ramps:
    return [("deploy", args.velocity_ramp)]
  out = []
  for chunk in args.deploy_ramps.split(";"):
    chunk = chunk.strip()
    if not chunk:
      continue
    name, ramp = chunk.split("=", 1)
    out.append((name.strip(), ramp.strip()))
  return out


def _run_one_ramp(env, player, args, session, out_dir, mediapy, name, ramp_text) -> dict:
  """Roll one ramp, render it, and return the per-phase statistics."""
  import csv as _csv
  import shutil as _shutil

  phases = parse_ramp(ramp_text)
  env.reset()
  player.reset_env_supermimic()
  player._gt_history = None

  mcmd = env.unwrapped.command_manager.get_term("motion")
  frames: list[np.ndarray] = []
  rows: list[dict] = []
  prev = (0.0, 0.0, 0.0)
  step_total = 0

  for p_idx, (steps, target) in enumerate(phases):
    resets_before = player.reset_count
    positions = []
    heights = []
    tilts = []
    for i in range(steps):
      frac = (i + 1) / steps
      cmd = tuple(prev[j] + (target[j] - prev[j]) * frac for j in range(3))
      if not args.deploy_no_clip:
        cmd = (float(np.clip(cmd[0], *args.clip_vx)), float(np.clip(cmd[1], *args.clip_vy)),
               float(np.clip(cmd[2], *args.clip_wz)))
      player.deploy_step(session, cmd)
      step_total += 1
      positions.append(mcmd.robot_anchor_pos_w[0, :2].detach().cpu().numpy())
      quat = mcmd.robot_anchor_quat_w[0]
      heights.append(float(mcmd.robot_anchor_pos_w[0, 2]))
      # tilt from the pelvis quaternion: angle between body z and world z
      tilts.append(float(np.degrees(np.arccos(np.clip(
        1.0 - 2.0 * (float(quat[1]) ** 2 + float(quat[2]) ** 2), -1.0, 1.0)))))
      frame = _render(env)
      if frame is not None:
        if args.overlay:
          lin_b = _quat_rot_inv(quat, mcmd.robot_anchor_lin_vel_w[0]).cpu().numpy()
          ang_b = _quat_rot_inv(quat, mcmd.robot_anchor_ang_vel_w[0]).cpu().numpy()
          frame = _draw_overlay(frame, [
            f"{name}  CMD vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}",
            f"ACT vx {lin_b[0]:+.2f}  vy {lin_b[1]:+.2f}  wz {ang_b[2]:+.2f}",
            f"phase {p_idx + 1}/{len(phases)}  t {step_total / 50.0:5.1f}s  "
            f"z {heights[-1]:.2f} m  tilt {tilts[-1]:4.1f}deg",
          ])
        frames.append(frame)

    arr = np.stack(positions)
    deltas = np.linalg.norm(np.diff(arr, axis=0), axis=1) if len(arr) > 1 else np.zeros(1)
    duration = max((len(arr) - 1) * 0.02, 1e-6)
    mean_speed = float(deltas.sum() / duration)
    displacement = float(np.linalg.norm(arr[-1] - arr[0])) if len(arr) > 1 else 0.0
    # signed axis speeds are what matters for a limit test
    dx = float(arr[-1][0] - arr[0][0])
    dy = float(arr[-1][1] - arr[0][1])
    cmd_txt = f"{target[0]:+.2f},{target[1]:+.2f},{target[2]:+.2f}"
    print(
      f"[replay] {name} phase{p_idx:02d} cmd={cmd_txt} mean_speed={mean_speed:.3f} "
      f"dx={dx:+.2f} dy={dy:+.2f} minZ={min(heights):.2f} maxTilt={max(tilts):4.1f} "
      f"resets={player.reset_count - resets_before} "
      f"{'FELL' if min(heights) < 0.45 else 'ok'}",
      flush=True,
    )
    rows.append({
      "phase": p_idx, "steps": steps, "cmd": cmd_txt,
      "mean_speed_mps": f"{mean_speed:.3f}", "dx_m": f"{dx:+.2f}", "dy_m": f"{dy:+.2f}",
      "min_height_m": f"{min(heights):.2f}", "max_tilt_deg": f"{max(tilts):.1f}",
      "resets": player.reset_count - resets_before,
    })
    prev = target

  video = out_dir / f"deploy_onnx_{name}.mp4"
  if frames:
    mediapy.write_video(str(video), frames, fps=50)
    _shutil.copy2(video, out_dir / f"deploy_onnx_{name}_mp4.pt")
    mediapy.write_image(str(out_dir / f"deploy_onnx_{name}_mid.png"),
                        frames[len(frames) // 2])
    _shutil.copy2(out_dir / f"deploy_onnx_{name}_mid.png",
                  out_dir / f"deploy_onnx_{name}_mid_png.pt")
    print(f"[replay] wrote {video} ({len(frames)} frames = {len(frames) / 50:.1f}s)",
          flush=True)
  with (out_dir / f"deploy_onnx_{name}_phases.csv").open("w", newline="",
                                                          encoding="utf-8") as fh:
    w = _csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  return {"name": name, "phases": len(rows)}


def run_deploy(env, player, args, out_dir, mediapy) -> int:
  """Deploy-path rollout; one video per ramp (per axis, for limit tests)."""
  import onnxruntime as _ort

  session = _ort.InferenceSession(args.deploy_onnx, providers=["CPUExecutionProvider"])
  meta = session.get_inputs()[0]
  print(
    f"[replay] deploy ONNX {Path(args.deploy_onnx).name} input {meta.name}"
    f"{tuple(meta.shape)}  clip={'OFF (limit test)' if args.deploy_no_clip else 'package'}",
    flush=True,
  )
  player.compare_torch = bool(args.compare_torch)
  for name, ramp in _ramp_list(args):
    print(f"[replay] === ramp {name}: {ramp}", flush=True)
    _run_one_ramp(env, player, args, session, out_dir, mediapy, name, ramp)
  print("[replay] deploy rollout done", flush=True)
  return 0


def dump_compiled_model(env, out_dir) -> None:
  """Write the env's compiled MJCF (plus the resolved sim options) for local parity work."""
  import mujoco as _mj

  path = out_dir / "mjlab_compiled.xml"
  model = env.unwrapped.sim.mj_model
  _mj.mj_saveLastXML(str(path), model)
  print(f"[replay] saved compiled model {path} ({path.stat().st_size} bytes)", flush=True)
  opt = (
    f"timestep={model.opt.timestep} integrator={model.opt.integrator} "
    f"cone={model.opt.cone} solver={model.opt.solver} iterations={model.opt.iterations} "
    f"ls_iterations={model.opt.ls_iterations} impratio={model.opt.impratio} "
    f"gravity={model.opt.gravity.tolist()}"
  )
  (out_dir / "mjlab_sim_options.txt").write_text(opt + "\n", encoding="utf-8")
  print(f"[replay] sim options: {opt}", flush=True)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--task-id", default="SuperMimic-GenCoord-G1")
  ap.add_argument("--model-dir", required=True)
  ap.add_argument("--out-dir", default="replay_out")
  ap.add_argument("--task", choices=("motion", "velocity"), default="motion")
  ap.add_argument("--motion-file", default=None)
  ap.add_argument("--clips", type=int, default=1, help="how many motion clips to replay")
  ap.add_argument(
    "--clip-indices",
    default=None,
    help="逗号分隔的片段索引列表（如 '13,60,28,22,79,87'），按指定 clip 首帧逐条回放",
  )
  ap.add_argument("--steps", type=int, default=500, help="steps per segment (50 Hz)")
  ap.add_argument("--velocity-script", default="0,0,0")
  ap.add_argument(
    "--velocity-ramp",
    default=None,
    help="joystick sweep: '<steps>@vx,vy,wz' phases joined by ':' , linearly interpolated "
    "between phase targets; records one long video plus per-phase measured speeds",
  )
  ap.add_argument("--overlay", action="store_true", default=True,
                  help="burn target/actual velocity text into the video")
  ap.add_argument("--no-overlay", dest="overlay", action="store_false")
  ap.add_argument("--dump-model", action="store_true", default=False,
                  help="write the env's compiled MJCF and exit (local parity work)")
  ap.add_argument("--deploy-ramps", default=None,
                  help="'name=ramp;name=ramp' -> one video per ramp (limit tests)")
  ap.add_argument("--deploy-no-clip", action="store_true", default=False,
                  help="bypass the package velocity clip (limit test only)")
  ap.add_argument("--clip-vx", type=float, nargs=2, default=(-0.1, 1.0))
  ap.add_argument("--clip-vy", type=float, nargs=2, default=(-0.1, 0.1))
  ap.add_argument("--clip-wz", type=float, nargs=2, default=(-1.5, 1.5))
  ap.add_argument("--compare-torch", action="store_true", default=False,
                  help="diff the ONNX action against the training actor each step")
  ap.add_argument("--deploy-onnx", default=None,
                  help="exported policy .onnx; runs the deploy obs/action path")
  ap.add_argument("--flush-sleep", type=float, default=0.0,
                  help="seconds to idle at the end so the uploader can drain its queue")
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  args = ap.parse_args()

  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(args.task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height
  if args.motion_file:
    motion_cmd = env_cfg.commands["motion"]
    motion_cmd.motion_file = args.motion_file

  # The runner cfg's slot_mix / velocity ranges come from the same env vars training used
  # (SM_MIX_VELOCITY, SM_VEL_RANGE), so replay matches the trained network's slot layout.
  runner_cfg = SuperMimicRunnerCfg()
  print(
    f"[replay] slot_mix={runner_cfg.slot_mix} vel_range_env="
    f"{os.environ.get('SM_VEL_RANGE', 'wide')}",
    flush=True,
  )

  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  )
  env.reset()

  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(Path(args.model_dir) / "world_model.pt", map_location=device))
  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(Path(args.model_dir) / "actor.pt", map_location=device))
  actor.eval()
  wm.dynamics.eval()

  player = HeadlessReplay(env, actor)
  player.setup_supermimic(
    dynamics=wm.dynamics,
    representation=wm.representation,
    num_steps_rollout=args.steps,
    sim_context=wm.sim_context,
    task_specs=actor.task_specs,
    initial_task=args.task,
  )

  import mediapy

  if args.dump_model:
    dump_compiled_model(env, out_dir)
    return 0

  if args.deploy_onnx:
    code = run_deploy(env, player, args, out_dir, mediapy)
    if args.flush_sleep > 0:
      import time

      print(f"[replay] idling {args.flush_sleep:.0f}s so uploads drain", flush=True)
      time.sleep(args.flush_sleep)
    return code

  if args.velocity_ramp:
    code = run_ramp(env, player, args, out_dir, mediapy)
    if args.flush_sleep > 0:
      import time

      print(f"[replay] idling {args.flush_sleep:.0f}s so uploads drain", flush=True)
      time.sleep(args.flush_sleep)
    return code

  rows: list[dict] = []
  mcmd_all = env.unwrapped.command_manager.get_term("motion")
  if args.task == "motion":
    if args.clip_indices:
      # 按用户指定的 clip 索引从各片段首帧开始精确回放，避免 sampling_mode="start" 重复播第 0 条
      ends_np = mcmd_all.motion.motion_ends.detach().cpu().numpy().tolist()
      names_list = list(getattr(mcmd_all.motion, "motion_names", []))
      segments = []
      for seq_i, tok in enumerate(args.clip_indices.split(",")):
        tok = tok.strip()
        if not tok:
          continue
        cid = int(tok)
        c_start = 0 if cid == 0 else int(ends_np[cid - 1])
        c_end = int(ends_np[cid])
        c_name = names_list[cid] if cid < len(names_list) else f"clip_{cid:03d}"
        # 精简文件名片段，保留可读性
        short = c_name.split("__")[-1]
        seg_name = f"motion_{seq_i:02d}_c{cid:02d}_{short}"
        segments.append((seg_name, None, (cid, c_name, c_start, c_end)))
    else:
      # The env samples clips from the (packed) motion file itself; each segment is a fresh
      # reset, so several segments cover several clips without reconfiguring the command.
      segments = [(f"motion_seg{i:02d}", None, None) for i in range(max(1, args.clips))]
  else:
    segments = [
      (f"vel_{i:02d}_{cmd[0]:+.2f}_{cmd[1]:+.2f}_{cmd[2]:+.2f}", cmd, None)
      for i, cmd in enumerate(parse_velocity_script(args.velocity_script))
    ]

  for name, cmd, clip_meta in segments:
    mcmd = env.unwrapped.command_manager.get_term("motion")
    seg_steps = args.steps
    clip_label = name
    if clip_meta is not None:
      cid, c_name, c_start, c_end = clip_meta
      mcmd._forced_start_frame = c_start
      seg_steps = min(args.steps, max(10, c_end - c_start - 2))
      clip_label = f"#{cid:02d} {c_name}"
    else:
      mcmd._forced_start_frame = None

    env.reset()
    player.reset_env_supermimic()
    player._gt_history = None
    if cmd is not None:
      for idx, value in enumerate(cmd):
        player.set_raw_goal(player.current_task, idx, value)
      print(f"[replay] segment {name}: cmd={cmd}", flush=True)

    frames, positions = [], []
    err_apos_list, err_bpos_list, err_jpos_list, z_list = [], [], [], []
    vx_list, vy_list, wz_list, tilt_list = [], [], [], []
    resets = 0
    for step in range(seg_steps):
      obs_prev = env.get_observations()
      curr_gt_states, curr_goals = obs_prev["full_state"], obs_prev["goal"]
      if player.curr_wm_aux is None:
        player.curr_wm_aux = player.representation.extract_aux_state(curr_gt_states)
        player.curr_pred_rep_state = player.representation.represent(curr_gt_states)
        player.sim_ctx = player.sim_context.read(env.unwrapped)
        player._gt_history = None
      if player.last_actions is None:
        player.last_actions = torch.zeros(
          (curr_gt_states.shape[0], player.dynamics.num_actions),
          device=curr_gt_states.device,
        )
      gt_aux = player.representation.extract_aux_state(curr_gt_states)
      actor_goal = player._build_actor_goal(curr_goals, gt_aux)
      gt_rep_state = player.representation.represent(curr_gt_states)
      proprio = player.representation.actor_obs_mode == "proprio"
      sensor = player.representation.compute_actor_sensor(
        gt_rep_state,
        player.sim_ctx,
        sim_actor_obs=obs_prev["actor"] if proprio else None,
      )
      player._gt_history = player._advance_history(player._gt_history, sensor)
      actor_obs = build_actor_obs_td({player.current_task: actor_goal}, player._gt_history)
      actions = player.policy(actor_obs)

      _, _, dones, _ = env.step(actions)
      player.last_actions = actions.clone().detach()

      # 采集本步实时跟踪指标与机体系三轴速度 / 躯干倾角
      e_ap = float(mcmd.metrics["error_anchor_pos"][0].detach().cpu())
      e_bp = float(mcmd.metrics["error_body_pos"][0].detach().cpu())
      e_jp = float(mcmd.metrics["error_joint_pos"][0].detach().cpu())
      rz = float(mcmd.robot_anchor_pos_w[0, 2].detach().cpu())
      q_wxyz = mcmd.robot_anchor_quat_w[0]
      lin_b = _quat_rot_inv(q_wxyz, mcmd.robot_anchor_lin_vel_w[0])
      ang_b = _quat_rot_inv(q_wxyz, mcmd.robot_anchor_ang_vel_w[0])
      act_vx, act_vy, act_wz = float(lin_b[0]), float(lin_b[1]), float(ang_b[2])
      gz = max(-1.0, min(1.0, 1.0 - 2.0 * float(q_wxyz[1] ** 2 + q_wxyz[2] ** 2)))
      tilt_deg = float(np.degrees(np.arccos(gz)))

      err_apos_list.append(e_ap)
      err_bpos_list.append(e_bp)
      err_jpos_list.append(e_jp)
      z_list.append(rz)
      vx_list.append(act_vx)
      vy_list.append(act_vy)
      wz_list.append(act_wz)
      tilt_list.append(tilt_deg)
      positions.append(mcmd.robot_anchor_pos_w[0, :2].detach().cpu().numpy())

      if bool(torch.any(dones)):
        resets += 1
        player.reset_env_supermimic()
        player._gt_history = None

      frame = _render(env)
      if frame is not None:
        if args.overlay and clip_meta is not None:
          frame = _draw_overlay(
            frame.copy(),
            [
              f"{clip_label}",
              f"t={step * 0.02:5.2f}s/{seg_steps * 0.02:.1f}s  z={rz:.2f}m  resets={resets}",
              f"err_anc={e_ap:.3f}m  err_body={e_bp:.3f}m  err_j={e_jp:.2f}rad",
            ],
            scale=1,
          )
        elif args.overlay and cmd is not None:
          frame = _draw_overlay(
            frame.copy(),
            [
              f"CMD  vx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}",
              f"ACT  vx {act_vx:+.2f}  vy {act_vy:+.2f}  wz {act_wz:+.2f}",
              f"t={step * 0.02:5.2f}s/{seg_steps * 0.02:.1f}s  z={rz:.2f}m  tilt={tilt_deg:4.1f}deg  resets={resets}",
            ],
            scale=1,
          )
        frames.append(frame)

    video = out_dir / f"{name}.mp4"
    if frames:
      mediapy.write_video(str(video), frames, fps=50)
      # The platform's file watcher only uploads *.pt, so mirror the video under a .pt name:
      # we download that artifact and rename it back to .mp4 locally.
      shutil.copy2(video, out_dir / f"{name}_mp4.pt")
      mid = frames[len(frames) // 2]
      still = out_dir / f"{name}_mid.png"
      mediapy.write_image(str(still), mid)
      shutil.copy2(still, out_dir / f"{name}_mid_png.pt")
      print(f"[replay] wrote {video} ({len(frames)} frames)", flush=True)
    else:
      print("[replay] no frames captured (render returned None)", flush=True)
    mean_speed = 0.0
    displacement = 0.0
    if len(positions) > 1:
      arr = np.stack(positions)
      deltas = np.linalg.norm(np.diff(arr, axis=0), axis=1)
      duration = (len(arr) - 1) * 0.02  # 50 Hz control
      mean_speed = float(deltas.sum() / duration)
      displacement = float(np.linalg.norm(arr[-1] - arr[0]))
    cmd_txt = clip_label if cmd is None else f"{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}"
    m_ap = float(np.mean(err_apos_list)) if err_apos_list else 0.0
    m_bp = float(np.mean(err_bpos_list)) if err_bpos_list else 0.0
    m_jp = float(np.mean(err_jpos_list)) if err_jpos_list else 0.0
    min_z = float(np.min(z_list)) if z_list else 0.0
    max_tilt = float(np.max(tilt_list)) if tilt_list else 0.0
    # 速度稳态均值跳过前 50 步（1.0 s 加速过渡期）
    skip = 50 if len(vx_list) > 100 else 0
    mean_vx = float(np.mean(vx_list[skip:])) if vx_list else 0.0
    mean_vy = float(np.mean(vy_list[skip:])) if vy_list else 0.0
    mean_wz = float(np.mean(wz_list[skip:])) if wz_list else 0.0
    print(
      f"[replay] {name}: steps={seg_steps} resets={resets} min_z={min_z:.3f}m max_tilt={max_tilt:.1f}deg "
      f"act(vx,vy,wz)=({mean_vx:+.3f},{mean_vy:+.3f},{mean_wz:+.3f}) "
      f"err_anc={m_ap:.3f}m err_body={m_bp:.3f}m err_j={m_jp:.3f}rad "
      f"mean_speed={mean_speed:.3f}m/s disp={displacement:.2f}m",
      flush=True,
    )
    rows.append({
      "segment": name,
      "cmd": cmd_txt,
      "steps": seg_steps,
      "frames": len(frames),
      "resets": resets,
      "min_z_m": f"{min_z:.3f}",
      "max_tilt_deg": f"{max_tilt:.1f}",
      "mean_vx_mps": f"{mean_vx:+.3f}",
      "mean_vy_mps": f"{mean_vy:+.3f}",
      "mean_wz_rads": f"{mean_wz:+.3f}",
      "err_anchor_m": f"{m_ap:.4f}",
      "err_body_m": f"{m_bp:.4f}",
      "err_joint_rad": f"{m_jp:.4f}",
      "mean_speed_mps": f"{mean_speed:.3f}",
      "displacement_m": f"{displacement:.2f}",
      "video": video.name if frames else "",
    })

  summary_csv = out_dir / "replay_summary.csv"
  with summary_csv.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])) if rows else None
    if w:
      w.writeheader()
      w.writerows(rows)
  if summary_csv.exists():
    # 镜像为 .pt 确保平台文件监听器自动回传诊断汇总表
    shutil.copy2(summary_csv, out_dir / "replay_summary_csv.pt")
  print(f"[replay] done -> {out_dir}", flush=True)
  if args.flush_sleep > 0:
    import time

    print(f"[replay] idling {args.flush_sleep:.0f}s so uploads drain", flush=True)
    time.sleep(args.flush_sleep)
  return 0


if __name__ == "__main__":
  sys.exit(main())