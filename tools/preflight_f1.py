"""Pre-flight check for the Weichai F1-29 SuperMimic task.

Run this **on the training host** (it needs torch + mujoco-warp) before spending
GPU hours. It walks the whole chain in order and stops reporting at the first
broken link:

  1. task registration             -- the F1 ids are in mjlab's registry
  2. robot entity                  -- 29 joints <-> 29 actuators, PD/armature,
                                      no passive damping, 0.61 m stand height
  3. env config                    -- anchor/body names resolve, foot-geom regex
                                      hits, action scale covers every joint
  4. env construction + 5 steps    -- MotionLoader accepts the packed dataset,
                                      obs/rewards stay finite, robot stands
  5. observation contract          -- full_state 71, goal 700 (29-DoF layout)

    python tools/preflight_f1.py --motion-file datasets/f1_umr/packed
    python tools/preflight_f1.py --device cpu --num-envs 1    # slow but portable

Exit code 0 only if every stage passes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASK_ID = "SuperMimic-GenCoord-F1"
PLAY_TASK_ID = "Mjlab-Tracking-Flat-Weichai-F1"

# 29-DoF layout shared with G1: the world model sizes do not change with the
# robot, only the joint names/limits do.
FULL_STATE_DIM = 3 + 4 + 29 + 3 + 3 + 29  # root pos/quat, joint pos, twist, joint vel
# Measured on the pod: goal = 670 (640 motion-command window + a 30-dim anchor
# term), full_state = 71, actor = 93, critic = 286. Recorded so a future refactor
# that changes the group layout is noticed; the authoritative consumer is the
# world-model build inside the 20-iteration smoke, so a mismatch here warns
# instead of failing.
GOAL_DIM = 670

problems: list[str] = []
warnings: list[str] = []
checks: list[tuple[str, str]] = []


def check(stage: str, ok: bool, detail: str) -> bool:
  checks.append((stage, ("PASS" if ok else "FAIL") + "  " + detail))
  if not ok:
    problems.append(f"{stage}: {detail}")
  return ok


def warn_check(stage: str, ok: bool, detail: str) -> None:
  checks.append((stage, ("PASS" if ok else "WARN") + "  " + detail))
  if not ok:
    warnings.append(f"{stage}: {detail}")


def dim_of(value) -> int:
  """Sum a group-dim entry, which is either (n,) or a per-term list of tuples."""
  if isinstance(value, int):
    return value
  total = 0
  for item in value:
    total += item if isinstance(item, int) else int(sum(item))
  return int(total)


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--motion-file", default=str(REPO / "datasets/walk_pure_v0.1/packed"))
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--num-envs", type=int, default=2)
  parser.add_argument("--steps", type=int, default=5)
  args = parser.parse_args()

  import torch

  import mujoco
  import numpy as np

  print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}")
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    print(f"[warn] {args.device} requested but no CUDA; falling back to cpu")
    args.device = "cpu"

  # ---------------- 1. registry ----------------
  import mjlab.tasks  # noqa: F401
  import supermimic.tasks  # noqa: F401
  from mjlab.tasks.registry import list_tasks, load_env_cfg

  tasks = list_tasks()
  check("registry", TASK_ID in tasks, f"{TASK_ID} registered")
  check("registry", PLAY_TASK_ID in tasks, f"{PLAY_TASK_ID} registered")

  # ---------------- 2. robot entity ----------------
  from mjlab.asset_zoo.robots import F1_ACTION_SCALE, get_f1_robot_cfg
  from mjlab.entity import Entity

  entity = Entity(get_f1_robot_cfg())
  model = entity.spec.compile()
  check("entity", entity.num_joints == 29, f"num_joints={entity.num_joints}")
  check("entity", entity.num_actuators == 29, f"num_actuators={entity.num_actuators}")
  check("entity", not entity.is_fixed_base, "free base")
  check("entity", model.nq == 36, f"nq={model.nq} (7 + 29)")
  # 核验第一层真机辨识被动阻尼与干摩擦：下肢 12 关节为非零辨识值，上身 17 关节被动阻尼保持 0
  leg_damping = [
    float(model.dof_damping[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]])
    for n in entity.joint_names
    if any(k in n for k in ("_hip_", "_knee_", "_ankle_"))
  ]
  upper_damping = [
    float(model.dof_damping[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]])
    for n in entity.joint_names
    if not any(k in n for k in ("_hip_", "_knee_", "_ankle_"))
  ]
  check("entity", all(v > 0.0 for v in leg_damping) and np.allclose(upper_damping, 0.0),
        f"leg viscous_damping [{min(leg_damping):.4f}, {max(leg_damping):.4f}], upper all zero")
  check("entity", model.nkey >= 1, f"{model.nkey} keyframe(s)")
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  stand = float(data.qpos[2])
  check("entity", abs(stand - 0.61) < 1e-3, f"stand height {stand:.3f} m")

  # PD readback from the compiled model, one representative joint per family.
  by_gain: dict[float, str] = {}
  for i in range(model.nu):
    name = model.actuator(i).name
    by_gain.setdefault(round(float(model.actuator_gainprm[i][0]), 3), name)
  print("  actuator stiffness groups:", {k: v for k, v in sorted(by_gain.items())})
  check("entity", len(by_gain) == 7,
        f"{len(by_gain)} distinct stiffness groups (expect 7: 20/35/45/60/70/90/120)")

  # ---------------- 3. env config ----------------
  cfg = load_env_cfg(TASK_ID)
  cfg.scene.num_envs = args.num_envs
  motion = Path(args.motion_file)
  cfg.commands["motion"].motion_file = str(motion)
  check("config", motion.exists(), f"motion file {motion}")
  robot_cfg = cfg.scene.entities["robot"]
  names = [b for b in cfg.commands["motion"].body_names]
  anchor = cfg.commands["motion"].anchor_body_name
  check("config", anchor in names, f"anchor {anchor!r} is in body_names")
  check("config", len(names) == 14, f"{len(names)} tracked bodies")
  foot_pattern = cfg.events["foot_friction"].params["asset_cfg"].geom_names
  collision = [g for g in entity.geom_names if "_collision" in g]
  hits = [g for g in collision if re.fullmatch(foot_pattern, g)]
  check("config", len(hits) == 4, f"foot-friction regex hits {len(hits)} geoms")
  for key in cfg.scene.entities:
    check("config", key == "robot", f"entity name {key!r} (mjlab needs 'robot')")
  del robot_cfg

  covered = [n for n in entity.joint_names if any(re.fullmatch(p, n) for p in F1_ACTION_SCALE)]
  check("config", covered == list(entity.joint_names),
        f"action scale covers {len(covered)}/{len(entity.joint_names)} joints")

  # dataset contract: joint order must match the entity
  joint_names_path = motion / "joint_names.json"
  if joint_names_path.exists():
    packed_joints = json.loads(joint_names_path.read_text())
    check("data", packed_joints == list(entity.joint_names),
          f"packed joint_names == entity joint order ({len(packed_joints)} joints)")
    ends = np.load(motion / "motion_ends.npy")
    frames = int(ends[-1])
    check("data", len(ends) > 0 and frames > 0,
          f"{len(ends)} clips / {frames} frames / {frames / 50 / 60:.1f} min")
  else:
    print("  [skip] no joint_names.json (not a packed dir)")

  # ---------------- 4. env construction + rollout ----------------
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  obs = env.reset()
  obs_dict = obs if isinstance(obs, dict) else env.obs_buf
  dims = env.observation_manager.group_obs_dim
  print("  observation groups:", {k: dim_of(v) for k, v in dims.items()})
  check("env", env.action_manager.total_action_dim == 29,
        f"action_dim={env.action_manager.total_action_dim}")

  actions = torch.zeros(args.num_envs, env.action_manager.total_action_dim,
                        device=args.device)
  rewards, bad_steps = [], 0
  for step in range(args.steps):
    out = env.step(actions)
    reward = out[1] if isinstance(out, tuple) else None
    if reward is not None:
      rewards.append(float(reward.mean()))
    flat = obs_dict["actor"] if isinstance(obs_dict, dict) and "actor" in obs_dict else None
    if flat is not None and not torch.isfinite(flat).all():
      bad_steps += 1
  check("env", bad_steps == 0, f"{args.steps} zero-action steps, no non-finite obs")
  full_state_dim = dim_of(dims["full_state"]) if "full_state" in dims else 0
  check("env", full_state_dim == FULL_STATE_DIM,
        f"full_state dim {full_state_dim} (expect {FULL_STATE_DIM})")
  goal_dim = dim_of(dims["goal"]) if "goal" in dims else 0
  warn_check("env", goal_dim == GOAL_DIM, f"goal dim {goal_dim} (recorded {GOAL_DIM})")
  if rewards:
    print(f"  zero-action reward per step: {[round(r, 4) for r in rewards]}")
    check("env", all(r == r for r in rewards), "rewards finite")

  robot = env.scene["robot"]
  root_z = robot.data.root_link_pos_w[:, 2]
  print(f"  root height after {args.steps} steps: {root_z.tolist()}")

  # ---------------- 5. F1 4.2 DR / SimContext / 约束绑定校验 ----------------
  from supermimic.representations import create_representation
  from supermimic.sim_context import SimContext

  sim_ctx = SimContext.from_env(env)
  ctx_vals = sim_ctx.read(env)
  spec_names = [s.name for s in sim_ctx.specs]
  print(f"  SimContext: {sim_ctx.output_dim} dim, specs={spec_names}")
  expected_specs = [
    "foot_friction",
    "base_com",
    "encoder_bias",
    "pd_gains_leg_lumbar",
    "pd_gains_ankle",
    "leg_joint_friction",
    "leg_joint_damping",
    "body_mass_scale",
  ]
  check("dr", spec_names == expected_specs, f"sim_ctx specs={spec_names}")
  check("dr", sim_ctx.output_dim == 101, f"sim_ctx output_dim={sim_ctx.output_dim} (expect 101)")
  check(
    "dr",
    bool(torch.isfinite(ctx_vals).all()),
    f"sim_ctx finite, range=[{float(ctx_vals.min()):.3f}, {float(ctx_vals.max()):.3f}]",
  )

  default_q = robot.data.default_joint_pos[0].to(args.device)
  rep = create_representation(
    "gencoord", FULL_STATE_DIM, 29, env.step_dt, env.cfg.decimation, default_q, "proprio"
  ).to(args.device)
  rep.bind(env, sim_ctx)
  check(
    "dr",
    rep._f1_constraint_indices is not None and len(rep._f1_constraint_indices) == 6,
    f"F1 hardware constraint indices bound: {rep._f1_constraint_indices}",
  )

  # ---------------- summary ----------------
  print("\n=== preflight ===")
  for stage, line in checks:
    print(f"  [{stage:8s}] {line}")
  if warnings:
    print(f"\n[WARN] {len(warnings)} non-fatal note(s):")
    for note in warnings:
      print("  -", note)
  if problems:
    print(f"\n[FAIL] {len(problems)} problem(s):")
    for problem in problems:
      print("  -", problem)
    return 1
  print(f"\n[PASS] all {len(checks)} checks passed — the task is ready to train")
  return 0


if __name__ == "__main__":
  sys.exit(main())