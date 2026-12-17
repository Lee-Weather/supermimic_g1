"""Export a 5-frame F1 SuperMimic velocity actor for F1_weilai."""

import argparse
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import TensorProto, helper, numpy_helper

from export_supermimic import build_mlp_nodes
from replay_f1_velocity_local import (
    ACTUATOR_SPECS_BY_PROFILE,
    DEFAULT_XML,
    FastVelocityPolicy,
    build_f1_model,
    match_spec,
)
from supermimic_ckpt import NORMALIZER_EPS, load_state_dict, strip_index_suffix


JOINTS = 29
HISTORY = 5
TERMS = (3, 3, JOINTS, JOINTS, JOINTS)
FRAME_SIZE = sum(TERMS)
HISTORY_SIZE = FRAME_SIZE * HISTORY
INPUT_SIZE = HISTORY_SIZE + 3


def build_model(weights):
    goal_dim = weights["goal_normalizers.velocity._mean"].size
    if goal_dim not in (3, 4):
        raise ValueError("Expected velocity or velocity plus run_mode")
    input_size = HISTORY_SIZE + goal_dim
    graph = helper.make_graph(
        [],
        "F1Super29Velocity",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, input_size])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, JOINTS])],
    )

    def constant(name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))

    def node(op, inputs, output, **attrs):
        graph.node.append(helper.make_node(op, inputs, [output], **attrs))

    for name, value in (("sqrt2", np.sqrt(2)), ("one", 1), ("half", 0.5)):
        constant(name, np.float32(value))
    # The public input groups history by observation term. The decoder expects frames.
    term_arrays = np.split(np.arange(HISTORY_SIZE), np.cumsum(TERMS)[:-1] * HISTORY)
    history_order = np.concatenate(
        [indices.reshape(HISTORY, width) for indices, width in zip(term_arrays, TERMS)], axis=1
    )
    constant("history_order", history_order.astype(np.int64))
    constant("goal_order", np.arange(HISTORY_SIZE, input_size, dtype=np.int64))
    node("Gather", ["obs", "history_order"], "history", axis=1)
    node("Gather", ["obs", "goal_order"], "goal", axis=1)
    for name, prefix in (("history", "obs_normalizer"), ("goal", "goal_normalizers.velocity")):
        constant(f"{name}_mean", weights[f"{prefix}._mean"].reshape(-1).astype(np.float32))
        constant(f"{name}_std", (weights[f"{prefix}._std"].reshape(-1) + NORMALIZER_EPS).astype(np.float32))
        node("Sub", [name, f"{name}_mean"], f"{name}_centered")
        node("Div", [f"{name}_centered", f"{name}_std"], f"{name}_normalized")
    node("Flatten", ["history_normalized"], "history_flat", axis=1)
    latent = build_mlp_nodes(graph, weights, "encoders.velocity", "goal_normalized", 32, goal_dim)
    node("Tanh", [latent], "latent")
    node("Concat", ["latent", "history_flat"], "decoder_input", axis=1)
    actions = build_mlp_nodes(graph, weights, "decoder", "decoder_input", JOINTS, 32 + HISTORY_SIZE)
    node("Identity", [actions], "actions")
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def deployment_parameters():
    model, names, q0, scales = build_f1_model(DEFAULT_XML, physics_profile="identified")
    joints = []
    # 腰部限位与脚踝宽松目标限位（腰部急停阈值由 rl_x1.yaml lumbar_guard_conf 独立配置）
    custom_limits = {
        "lumbar_pitch_joint": (-0.16, 0.65),
        "lumbar_roll_joint": (-0.25, 0.25),
        "left_ankle_pitch_joint": (-0.45, 0.50),
        "right_ankle_pitch_joint": (-0.45, 0.50),
        "left_ankle_roll_joint": (-0.40, 0.40),
        "right_ankle_roll_joint": (-0.40, 0.40),
    }
    for name, rest, scale in zip(names, q0, scales):
        _, kp, kd, effort, *_ = match_spec(name, ACTUATOR_SPECS_BY_PROFILE["identified"])
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lower, upper = model.jnt_range[index].tolist()
        if name in custom_limits:
            lower, upper = custom_limits[name]
        joints.append(dict(
            name=name, q0=float(rest), action_scale=float(scale), kp=kp, kd=kd,
            effort_limit=effort, min_position=lower, max_position=upper,
            joint_pd_torque="_ankle_" in name,
        ))
    return {"joints": joints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy-name", default=None, help="ONNX filename override")
    args = parser.parse_args()

    reference = FastVelocityPolicy(args.actor)
    if (reference.obs_dim, reference.history_length) != (FRAME_SIZE, HISTORY):
        raise ValueError("Expected a 93-channel F1 actor with five observation frames")
    weights = strip_index_suffix(load_state_dict(str(args.actor)))
    params = deployment_parameters()
    model = build_model(weights)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(41)
    worst = 0.0
    for _ in range(24):
        history = rng.normal(reference.obs_mean, reference.obs_std, (HISTORY, FRAME_SIZE)).astype(np.float32)
        goal = rng.uniform([-0.7, -0.5, -2.0], [1.1, 0.5, 2.0]).astype(np.float32)
        if reference.goal_mean.size == 4:
            goal = np.array([0, 0, 0, _ % 2], dtype=np.float32)
        terms = np.split(history, np.cumsum(TERMS)[:-1], axis=1)
        obs = np.concatenate([*(term.ravel() for term in terms), goal])[None]
        action = session.run(["actions"], {"obs": obs})[0][0]
        expected = reference(goal, history)
        np.testing.assert_allclose(action, expected, rtol=0, atol=1e-4)
        worst = max(worst, float(np.max(np.abs(action - expected))))

    args.out.mkdir(parents=True, exist_ok=True)
    if reference.goal_mean.size == 4:
        params["command_order"] = ["vx", "vy", "wz", "run_mode"]
        name = args.policy_name or "jog_61.onnx"
    else:
        name = args.policy_name or "super_29.onnx"
    policy = args.out / name
    params["policy_file"] = policy.name
    onnx.save(model, policy)
    with args.actor.open("rb") as actor:
        params["actor_sha256"] = hashlib.file_digest(actor, "sha256").hexdigest()
    params["onnx_sha256"] = hashlib.sha256(policy.read_bytes()).hexdigest()
    (args.out / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    print(f"{policy}: 24 parity samples, seed 41, max absolute error {worst:.3g}")


if __name__ == "__main__":
    main()
