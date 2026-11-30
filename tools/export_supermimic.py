#!/usr/bin/env python3
"""Package a SuperMimic checkpoint as a deployable ONNX policy (+ deploy.yaml + manifest).

Needs no torch: the checkpoint is read straight out of the ``torch.save`` zip with numpy
(see ``tools/supermimic_ckpt.py``), the MLP is re-emitted as ONNX ops, and the two
empirical normalizers are folded into the graph so the C++ side sees raw inputs.

Contract produced here (matches what ``deploy/include/supermimic/package.h`` validates):

    input  ``obs``     float32 [1, goal_dim + 68]   = [goal(task), rep_state]
    output ``actions`` float32 [1, 29]

with ``rep_state = [z, g_b(3), v_b(3), w_b(3), qj(29), vj(29)]`` and
``q_des = default_joint_pos + action_scale[j] * action[j]``, where ``action_scale`` is the
per-joint vector the policy was trained with (``0.25 * effort_limit / kp``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_robot_constants as g1  # noqa: E402
from supermimic_ckpt import (  # noqa: E402
    NORMALIZER_EPS,
    forward_numpy,
    load_state_dict,
    strip_index_suffix,
)

REP_STATE_DIM = 68
GOAL_DIMS = {"velocity": 3, "motion": 640}
ACTION_DIM = 29
WORLD_MODEL = "world_model.pt"
ACTION_SCALE_MODE = "per_joint"


def action_scale_from_world_model(model_dir: Path, kp, effort) -> list[float]:
  """Recover the per-joint action scale the policy was trained with.

  ``world_model.pt`` keeps ``dynamics.action_scale`` / ``dynamics.action_offset`` because the
  dynamics module is built from the env's action term. The offset doubles as a check that the
  joint order in this package matches training.
  """
  path = model_dir / WORLD_MODEL
  formula = [0.25 * e / k for e, k in zip(effort, kp)]
  if not path.exists():
    print(f"[WARN] {path} missing; falling back to 0.25*effort/kp (verified equivalent)")
    return formula
  sd = load_state_dict(str(path))
  scale = [float(v) for v in sd["dynamics.action_scale"].reshape(-1)]
  offset = [float(v) for v in sd["dynamics.action_offset"].reshape(-1)]
  worst_scale = max(abs(a - b) for a, b in zip(scale, formula))
  if worst_scale > 1e-3:
    raise SystemExit(
      f"[FAIL] action_scale in {path} disagrees with 0.25*effort/kp by {worst_scale:.2e}")
  from g1_robot_constants import default_joint_pos as _dq
  worst_offset = max(abs(a - b) for a, b in zip(offset, _dq()))
  if worst_offset > 1e-3:
    raise SystemExit(
      f"[FAIL] action_offset in {path} disagrees with default_joint_pos by "
      f"{worst_offset:.3f} rad -> joint order mismatch")
  print(f"[ok] action_scale from {WORLD_MODEL}: {len(scale)} joints, "
        f"{sorted({round(v, 4) for v in scale})}")
  print(f"[ok] action_offset matches default_joint_pos (max {worst_offset:.1e} rad)")
  return scale
LAYER_NORM_EPS = 1e-5  # torch.nn.LayerNorm default
BEYONDMIMIC_YAML = (
    "deploy/G1_deploy/deploy/robots/g1_29dof/config/policy/beyondmimic/"
    "dance2_subject3_30s/deploy.yaml"
)


def sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
  """Byte hash; use for binary artefacts (ONNX)."""
  return sha256_bytes(path.read_bytes())


def sha256_text(path: Path) -> str:
  """Line-ending independent hash for text artefacts (deploy.yaml).

  A CRLF checkout and an LF checkout of the same content must agree, otherwise the manifest
  says "corrupted" for a file git merely re-normalised.
  """
  return sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def build_mlp_nodes(graph, weights, prefix, x_name, out_dim, in_dim):
    """Append ``Linear -> LayerNorm -> GELU`` blocks for one ``build_mlp`` Sequential.

    ``build_mlp`` emits ``Linear(0), LayerNorm(1), GELU, Linear(3), LayerNorm(4), ...``
    (the GELU is stateless, so torch's Sequential skips an index) — walk the parameters
    that actually exist instead of assuming a fixed stride.
    """
    indices = sorted(
        int(k[len(prefix) + 1 : -len(".weight")])
        for k in weights
        if k.startswith(prefix + ".") and k.endswith(".weight")
    )
    node_out = x_name
    for i in indices:
        w_raw = weights[f"{prefix}.{i}.weight"]
        b_raw = weights[f"{prefix}.{i}.bias"].reshape(-1)
        if w_raw.ndim == 2:  # Linear: MatMul(x, W^T) + b (Add broadcasts a 1-D bias)
            w = numpy_helper.from_array(
                np.ascontiguousarray(w_raw.T.astype(np.float32)), name=f"{prefix}_w{i}"
            )
            b = numpy_helper.from_array(b_raw.astype(np.float32), name=f"{prefix}_b{i}")
            graph.initializer.extend([w, b])
            mm_out = f"{prefix}_mm{i}"
            graph.node.append(
                helper.make_node("MatMul", [node_out, w.name], [mm_out],
                                 name=f"{prefix}_mm{i}")
            )
            lin_out = f"{prefix}_lin{i}"
            graph.node.append(
                helper.make_node("Add", [mm_out, b.name], [lin_out],
                                 name=f"{prefix}_lin{i}")
            )
            node_out = lin_out
            continue
        # LayerNorm: weight/bias are 1-D gains
        g = numpy_helper.from_array(w_raw.reshape(-1).astype(np.float32), name=f"{prefix}_g{i}")
        beta = numpy_helper.from_array(b_raw.astype(np.float32), name=f"{prefix}_lnb{i}")
        graph.initializer.extend([g, beta])
        ln_out = f"{prefix}_ln{i}"
        graph.node.append(
            helper.make_node(
                "LayerNormalization", [node_out, g.name, beta.name], [ln_out],
                name=f"{prefix}_ln{i}", axis=-1, epsilon=LAYER_NORM_EPS,
            )
        )
        # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        for op, inputs, out in (
            ("Div", [ln_out, "sqrt2"], f"{prefix}_d{i}"),
            ("Erf", [f"{prefix}_d{i}"], f"{prefix}_e{i}"),
            ("Add", [f"{prefix}_e{i}", "one"], f"{prefix}_a{i}"),
            ("Mul", [ln_out, "half"], f"{prefix}_h{i}"),
            ("Mul", [f"{prefix}_h{i}", f"{prefix}_a{i}"], f"{prefix}_gelu{i}"),
        ):
            graph.node.append(helper.make_node(op, inputs, [out], name=out))
        node_out = f"{prefix}_gelu{i}"
    return node_out


def export(task: str, weights: dict[str, np.ndarray], out_dir: Path) -> dict:
    goal_dim = GOAL_DIMS[task]
    obs_dim = goal_dim + REP_STATE_DIM
    # 与 config/policy/velocity/v0 同构： exported/policy.onnx + params/deploy.yaml
    out_path = out_dir / "exported" / "policy.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    graph = helper.make_graph(
        [],
        f"supermimic_{task}",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, ACTION_DIM])],
    )
    for const_name, value in (("sqrt2", np.sqrt(2.0)), ("one", 1.0), ("half", 0.5)):
        graph.initializer.append(
            numpy_helper.from_array(np.array(value, dtype=np.float32), name=const_name)
        )

    # 1) split [goal, rep_state]; opset 17 takes the split sizes as an input tensor
    graph.initializer.append(
        numpy_helper.from_array(
            np.array([goal_dim, REP_STATE_DIM], dtype=np.int64), name="split_sizes"
        )
    )
    graph.node.append(
        helper.make_node(
            "Split", ["obs", "split_sizes"], ["goal_raw", "rep_raw"], name="split", axis=1
        )
    )
    # 2) fold both empirical normalizers: (x - mean) / (std + eps)
    for tag, raw_name, prefix in (
        (task, "goal_raw", f"goal_normalizers.{task}"),
        ("obs", "rep_raw", "obs_normalizer"),
    ):
        mean = weights[f"{prefix}._mean"].reshape(-1).astype(np.float32)
        std = (weights[f"{prefix}._std"].reshape(-1) + NORMALIZER_EPS).astype(np.float32)
        graph.initializer.append(numpy_helper.from_array(mean, name=f"{tag}_mean"))
        graph.initializer.append(numpy_helper.from_array(std, name=f"{tag}_std"))
        graph.node.append(
            helper.make_node("Sub", [raw_name, f"{tag}_mean"], [f"{tag}_sub"], name=f"{tag}_sub")
        )
        graph.node.append(
            helper.make_node("Div", [f"{tag}_sub", f"{tag}_std"], [f"{tag}_norm"], name=f"{tag}_norm")
        )

    # 3) encoder -> tanh latent
    enc_out = build_mlp_nodes(graph, weights, f"encoders.{task}", f"{task}_norm",
                              weights[f"encoders.{task}.12.bias"].size, goal_dim)
    graph.node.append(helper.make_node("Tanh", [enc_out], ["latent"], name="latent"))

    # 4) decoder over [latent, rep_state_normalized]
    graph.node.append(
        helper.make_node("Concat", ["latent", "obs_norm"], ["dec_in"], name="concat", axis=1)
    )
    dec_out = build_mlp_nodes(graph, weights, "decoder", "dec_in",
                              ACTION_DIM, weights["decoder.0.weight"].shape[1])
    graph.node.append(helper.make_node("Identity", [dec_out], ["actions"], name="actions"))

    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)],
        producer_name="supermimic_export",
    )
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, out_path)

    # parity: independent numpy reference vs onnxruntime
    rng = np.random.default_rng(20261127)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_err = 0.0
    for _ in range(64):
        obs = np.zeros(obs_dim, dtype=np.float32)
        obs[0:goal_dim] = rng.uniform(-1.0, 1.0, goal_dim)
        obs[goal_dim + 0] = rng.uniform(0.60, 0.90)          # z
        obs[goal_dim + 1:goal_dim + 4] = rng.normal(0, 0.3, 3)   # g_b
        obs[goal_dim + 4:goal_dim + 7] = rng.normal(0, 0.4, 3)   # v_b
        obs[goal_dim + 7:goal_dim + 10] = rng.normal(0, 0.6, 3)  # w_b
        obs[goal_dim + 10:goal_dim + 39] = rng.normal(0, 0.5, ACTION_DIM)  # qj
        obs[goal_dim + 39:goal_dim + 68] = rng.normal(0, 1.0, ACTION_DIM)  # vj
        got = session.run(["actions"], {"obs": obs[None, :]})[0][0]
        ref = forward_numpy(weights, task, obs)
        max_err = max(max_err, float(np.abs(got - ref).max()))
    print(f"  {task}: obs_dim={obs_dim} parity max_abs_err={max_err:.3e}")
    return {
        "task": task,
        "policy": "../exported/" + out_path.name,
        "obs_dim": obs_dim,
        "goal_dim": goal_dim,
        "parity_max_abs_err": max_err,
        "policy_sha256": sha256(out_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--model-dir", default="models/g1_walk_velocity_30k_20261126")
    ap.add_argument("--tasks", nargs="+", default=["velocity"], choices=["velocity", "motion"])
    ap.add_argument("--entry-pose", choices=("default", "mean"), default="default",
                    help="default: policy zero-action pose; mean: training-data mean")
    ap.add_argument("--clip-vx", type=float, nargs=2, default=(-0.3, 0.8),
                    help="deploy vx clip (must stay inside the trained range)")
    ap.add_argument("--clip-vy", type=float, nargs=2, default=(-0.2, 0.2))
    ap.add_argument("--clip-wz", type=float, nargs=2, default=(-1.2, 1.2))
    ap.add_argument("--trained-vel-range", choices=("conservative", "wide"),
                    default="conservative",
                    help="command bucket the checkpoint was trained with")
    ap.add_argument(
        "--output",
        default="deploy/G1_deploy/deploy/robots/g1_29dof/config/policy/supermimic/v1",
    )
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    model_dir = repo / args.model_dir
    out_dir = repo / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = strip_index_suffix(load_state_dict(str(model_dir / "actor.pt")))
    print(f"loaded {len(weights)} tensors from {model_dir/'actor.pt'}")

    exported = [export(task, weights, out_dir) for task in args.tasks]

    table = g1.actuator_table()
    default_q = g1.default_joint_pos()
    table = g1.actuator_table()          # dict: joint name -> {kp, kd, effort, ...}
    order = g1.JOINT_ORDER
    kp_vec = [table[name]["kp"] for name in order]
    effort_vec = [table[name]["effort"] for name in order]
    action_scale = action_scale_from_world_model(model_dir, kp_vec, effort_vec)
    lower, upper = g1.joint_limits(repo / g1.G1_XML)

    beyond = yaml.safe_load((repo / BEYONDMIMIC_YAML).read_text(encoding="utf-8"))
    # Entry pose for FixStand / takeover check.
    #   default: the policy's zero-action pose (action offset) -> natural stand, no target jump
    #   mean:    centre of the training distribution (arms sit ~26 deg out in the data, so this
    #            looks like "arms spread" even though it is in-distribution)
    if args.entry_pose == "mean":
        entry_pose = [round(float(v), 6)
                      for v in weights["obs_normalizer._mean"].reshape(-1)[10:39]]
        entry_pose_mode = "mean"
    else:
        entry_pose = [round(float(v), 6) for v in default_q]
        entry_pose_mode = "default"
    config = {
        "format": "supermimic_g1_gencoord_v1",
        "policy": {e["task"]: e["policy"] for e in exported},
        "step_dt": 0.02,
        "action_dim": ACTION_DIM,
        "action_scale_mode": ACTION_SCALE_MODE,
        "action_scale": [round(v, 6) for v in action_scale],
        "rep_state_dim": REP_STATE_DIM,
        "rep_state_layout": ["z", "g_b", "v_b", "w_b", "qj", "vj"],
        "observation_dim": {e["task"]: e["obs_dim"] for e in exported},
        "goal_dim": {e["task"]: e["goal_dim"] for e in exported},
        "goal_layout": {
            "velocity": ["vx_b", "vy_b", "wz_b"],
            "motion": "10 frames x stride 5 of [qj(29), vj(29)] then 10 x rot6d(60)",
        },
        "anchor_body_name": "pelvis",
        "joint_names": g1.JOINT_ORDER,
        "sdk_indices": g1.sdk_indices(),
        "default_joint_pos": [round(v, 6) for v in default_q],
        "kp": [round(table[j]["kp"], 6) for j in g1.JOINT_ORDER],
        "kd": [round(table[j]["kd"], 6) for j in g1.JOINT_ORDER],
        "effort_limit": [table[j]["effort"] for j in g1.JOINT_ORDER],
        "velocity_limit": [table[j]["velocity"] for j in g1.JOINT_ORDER],
        "joint_lower": lower,
        "joint_upper": upper,
        # What the velocity encoder was actually trained on. The deploy clip below must
        # be a subset (enforced by supermimic::Package::validate).
        "training_ranges": {
            "bucket": "conservative" if args.trained_vel_range == "conservative" else "wide",
            "vx": [-0.3, 1.1] if args.trained_vel_range == "conservative" else [-1.5, 1.5],
            "vy": [-0.2, 0.2] if args.trained_vel_range == "conservative" else [-0.5, 0.5],
            "wz": [-2.0, 2.0] if args.trained_vel_range == "conservative" else [-3.14, 3.14],
            "command_noise": [0.25, 0.1, 0.4] if args.trained_vel_range == "conservative"
                             else [0.5, 0.5, 0.785],
            "window_frames": 25,
            "note": "deploy does NOT add command noise; ranges are the outer envelope",
        },
        "entry_pose_mode": entry_pose_mode,
        "entry_pose": entry_pose,
        "safety": {
            "max_start_error": 0.6,
            "max_tilt_rad": 0.85,
            "max_anchor_error_m": 0.35,
            "max_target_speed_rad_s": 8.0,
            "velocity_command_clip": {
                "vx": [args.clip_vx[0], args.clip_vx[1]],
                "vy": [args.clip_vy[0], args.clip_vy[1]],
                "wz": [args.clip_wz[0], args.clip_wz[1]],
            },
        },
        "kinematics": beyond["kinematics"],
        "normalizer": {"embedded": True, "epsilon": NORMALIZER_EPS},
    }
    params_dir = out_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    (params_dir / "deploy.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    manifest = {
        "checkpoint": "actor.pt",
        "checkpoint_path": str(model_dir / "actor.pt"),
        "checkpoint_sha256": sha256(model_dir / "actor.pt"),
        "tasks": exported,
        "joint_order": "policy == MJCF == G1 SDK motor order (identity sdk_indices)",
        "action_scale": [round(v, 6) for v in action_scale],
        "normalizer_epsilon": NORMALIZER_EPS,
        "deploy_yaml_sha256": sha256_text(params_dir / "deploy.yaml"),
    }
    (params_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_dir}/{{params/deploy.yaml,params/manifest.json,exported/policy.onnx}}")
    print(json.dumps({e['task']: f"{e['policy_sha256'][:12]} obs={e['obs_dim']}" for e in exported},
                     indent=2))
    worst = max(e["parity_max_abs_err"] for e in exported)
    if worst > 2e-4:
        print(f"[FAIL] parity {worst:.3e} exceeds 2e-4")
        return 1
    print(f"[PASS] parity {worst:.3e} <= 2e-4")
    return 0


if __name__ == "__main__":
    sys.exit(main())