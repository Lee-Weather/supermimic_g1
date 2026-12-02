#!/usr/bin/env python3
"""将 `HLC 检查点 + 冻结 SuperMimic 底座 actor.pt` 合并导出为标准单图部署包（无需 torch）。

导出契约与 `tools/export_supermimic.py`、`tools/check_supermimic_package.py`、
`tools/sim_startup_sequence.py` 及 `deploy/G1_deploy` 100% 兼容：

    input  ``obs``     float32 [1, 71] = [cmd(3), rep_state(68)]
    output ``actions`` float32 [1, 29]

内部计算图：
    obs[1, 71]
      ├─ Split([3, 68]) -> cmd_raw[1, 3], rep_raw[1, 68]
      ├─ cmd_norm = (cmd_raw - cmd_mean) / (cmd_std + 0.01)
      ├─ obs_norm = (rep_raw - obs_mean) / (obs_std + 0.01)
      ├─ hlc_in   = Concat([cmd_norm, obs_norm], axis=1)      # [1, 71]
      ├─ latent   = Tanh(HLC_MLP(hlc_in))                     # [1, 32]
      ├─ dec_in   = Concat([latent, obs_norm], axis=1)        # [1, 100]
      └─ actions  = Frozen_Decoder_MLP(dec_in)                # [1, 29]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_supermimic as exp_base  # noqa: E402
import g1_robot_constants as g1  # noqa: E402
from supermimic_ckpt import (  # noqa: E402
  NORMALIZER_EPS,
  gelu,
  layer_norm,
  load_state_dict,
  mlp_layers,
  normalize,
  strip_index_suffix,
)

CMD_DIM = 3
REP_STATE_DIM = 68
OBS_DIM = CMD_DIM + REP_STATE_DIM
ACTION_DIM = 29


def _run_mlp_numpy(weights: dict[str, np.ndarray], prefix: str, x: np.ndarray) -> np.ndarray:
  """纯 NumPy 前向计算一个 `build_mlp` Sequential 模块。"""
  for kind, _, params in mlp_layers(weights, prefix):
    if kind == "linear":
      x = x @ params[0].T + params[1]
    elif kind == "layernorm":
      x = layer_norm(x, params[0], params[1])
    else:
      x = gelu(x)
  return x


def forward_hlc_numpy(
  hlc_weights: dict[str, np.ndarray],
  base_weights: dict[str, np.ndarray],
  obs: np.ndarray,
) -> np.ndarray:
  """单样本纯 NumPy 参考推理，用于校验 ONNX 数值一致性。"""
  cmd = obs[None, :CMD_DIM]
  rep = obs[None, CMD_DIM:]
  cmd_n = normalize(
    cmd,
    hlc_weights["actor_state_dict.cmd_mean"].reshape(1, -1),
    hlc_weights["actor_state_dict.cmd_std"].reshape(1, -1),
  )
  obs_n = normalize(
    rep,
    base_weights["obs_normalizer._mean"].reshape(1, -1),
    base_weights["obs_normalizer._std"].reshape(1, -1),
  )
  hlc_in = np.concatenate([cmd_n, obs_n], axis=-1)
  latent = np.tanh(_run_mlp_numpy(hlc_weights, "actor_state_dict.mlp", hlc_in))
  dec_in = np.concatenate([latent, obs_n], axis=-1)
  return _run_mlp_numpy(base_weights, "decoder", dec_in)[0]


def export_merged_onnx(
  hlc_weights: dict[str, np.ndarray],
  base_weights: dict[str, np.ndarray],
  out_dir: Path,
) -> dict:
  """合并构建单一 `exported/policy.onnx` 并跑 64 组随机采样数值对拍。"""
  # 交叉校验 HLC 中记录的 obs 统计量与冻结底座一致
  if "actor_state_dict.obs_mean" in hlc_weights:
    diff_m = float(
      np.abs(
        hlc_weights["actor_state_dict.obs_mean"].reshape(-1)
        - base_weights["obs_normalizer._mean"].reshape(-1)
      ).max()
    )
    if diff_m > 1e-4:
      raise SystemExit(
        f"[FAIL] HLC 的 obs_mean 与底座 actor.pt 不一致 (max_diff={diff_m:.3e})，请核对是否配错底座！"
      )

  out_path = out_dir / "exported" / "policy.onnx"
  out_path.parent.mkdir(parents=True, exist_ok=True)

  graph = helper.make_graph(
    [],
    "supermimic_hlc_velocity",
    [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, OBS_DIM])],
    [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, ACTION_DIM])],
  )
  for const_name, value in (("sqrt2", np.sqrt(2.0)), ("one", 1.0), ("half", 0.5)):
    graph.initializer.append(
      numpy_helper.from_array(np.array(value, dtype=np.float32), name=const_name)
    )

  # 1) 拆分 [cmd(3), rep_state(68)]
  graph.initializer.append(
    numpy_helper.from_array(np.array([CMD_DIM, REP_STATE_DIM], dtype=np.int64), name="split_sizes")
  )
  graph.node.append(
    helper.make_node("Split", ["obs", "split_sizes"], ["cmd_raw", "rep_raw"], name="split", axis=1)
  )

  # 2) 折叠两组归一化器：(x - mean) / (std + eps)
  norm_specs = (
    (
      "cmd",
      "cmd_raw",
      hlc_weights["actor_state_dict.cmd_mean"].reshape(-1).astype(np.float32),
      (hlc_weights["actor_state_dict.cmd_std"].reshape(-1) + NORMALIZER_EPS).astype(np.float32),
    ),
    (
      "obs",
      "rep_raw",
      base_weights["obs_normalizer._mean"].reshape(-1).astype(np.float32),
      (base_weights["obs_normalizer._std"].reshape(-1) + NORMALIZER_EPS).astype(np.float32),
    ),
  )
  for tag, raw_name, mean, std in norm_specs:
    graph.initializer.append(numpy_helper.from_array(mean, name=f"{tag}_mean"))
    graph.initializer.append(numpy_helper.from_array(std, name=f"{tag}_std"))
    graph.node.append(
      helper.make_node("Sub", [raw_name, f"{tag}_mean"], [f"{tag}_sub"], name=f"{tag}_sub")
    )
    graph.node.append(
      helper.make_node("Div", [f"{tag}_sub", f"{tag}_std"], [f"{tag}_norm"], name=f"{tag}_norm")
    )

  # 3) 状态感知 HLC: Concat([cmd_norm, obs_norm]) -> HLC_MLP -> Tanh -> latent[1, 32]
  graph.node.append(
    helper.make_node("Concat", ["cmd_norm", "obs_norm"], ["hlc_in"], name="concat_hlc", axis=1)
  )
  hlc_out = exp_base.build_mlp_nodes(
    graph, hlc_weights, "actor_state_dict.mlp", "hlc_in", 32, OBS_DIM
  )
  graph.node.append(helper.make_node("Tanh", [hlc_out], ["latent"], name="latent"))

  # 4) 冻结底座 Decoder: Concat([latent, obs_norm]) -> Decoder_MLP -> actions[1, 29]
  graph.node.append(
    helper.make_node("Concat", ["latent", "obs_norm"], ["dec_in"], name="concat_dec", axis=1)
  )
  dec_out = exp_base.build_mlp_nodes(
    graph,
    base_weights,
    "decoder",
    "dec_in",
    ACTION_DIM,
    base_weights["decoder.0.weight"].shape[1],
  )
  graph.node.append(helper.make_node("Identity", [dec_out], ["actions"], name="actions"))

  model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 17)],
    producer_name="supermimic_hlc_export",
  )
  model.ir_version = 9
  onnx.checker.check_model(model)
  onnx.save(model, out_path)

  # 64 组随机采样 NumPy vs ONNXRuntime 数值一致性对拍
  rng = np.random.default_rng(20261202)
  session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
  max_err = 0.0
  for _ in range(64):
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:CMD_DIM] = rng.uniform(-1.0, 1.0, CMD_DIM)
    obs[CMD_DIM + 0] = rng.uniform(0.60, 0.90)
    obs[CMD_DIM + 1 : CMD_DIM + 4] = rng.normal(0, 0.3, 3)
    obs[CMD_DIM + 4 : CMD_DIM + 7] = rng.normal(0, 0.4, 3)
    obs[CMD_DIM + 7 : CMD_DIM + 10] = rng.normal(0, 0.6, 3)
    obs[CMD_DIM + 10 : CMD_DIM + 39] = rng.normal(0, 0.5, ACTION_DIM)
    obs[CMD_DIM + 39 : CMD_DIM + 68] = rng.normal(0, 1.0, ACTION_DIM)
    got = session.run(["actions"], {"obs": obs[None, :]})[0][0]
    ref = forward_hlc_numpy(hlc_weights, base_weights, obs)
    max_err = max(max_err, float(np.abs(got - ref).max()))

  print(f"  hlc+decoder(velocity): obs_dim={OBS_DIM} parity max_abs_err={max_err:.3e}")
  return {
    "task": "velocity",
    "policy": "../exported/" + out_path.name,
    "obs_dim": OBS_DIM,
    "goal_dim": CMD_DIM,
    "parity_max_abs_err": max_err,
    "policy_sha256": exp_base.sha256(out_path),
  }


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--repo", default=".")
  ap.add_argument("--model-dir", default="models/g1_walk90_motion_30k_20261201",
                  help="冻结底座目录（含 actor.pt 与 world_model.pt）")
  ap.add_argument("--hlc-ckpt", required=True, help="阶段 2a 或 2b 产出的 HLC .pt 检查点")
  ap.add_argument("--entry-pose", choices=("default", "mean"), default="default")
  ap.add_argument("--clip-vx", type=float, nargs=2, default=(-0.5, 0.8))
  ap.add_argument("--clip-vy", type=float, nargs=2, default=(-0.3, 0.3))
  ap.add_argument("--clip-wz", type=float, nargs=2, default=(-1.2, 1.2))
  ap.add_argument("--train-vx", type=float, nargs=2, default=(-0.7, 1.1))
  ap.add_argument("--train-vy", type=float, nargs=2, default=(-0.5, 0.5))
  ap.add_argument("--train-wz", type=float, nargs=2, default=(-2.0, 2.0))
  ap.add_argument("--output", default="models/deploy_supermimic/hlc_v1")
  args = ap.parse_args()

  repo = Path(args.repo).resolve()
  model_dir = (repo / args.model_dir) if not Path(args.model_dir).is_absolute() else Path(args.model_dir)
  hlc_path = (repo / args.hlc_ckpt) if not Path(args.hlc_ckpt).is_absolute() else Path(args.hlc_ckpt)
  out_dir = (repo / args.output) if not Path(args.output).is_absolute() else Path(args.output)
  out_dir.mkdir(parents=True, exist_ok=True)

  base_weights = strip_index_suffix(load_state_dict(str(model_dir / "actor.pt")))
  hlc_weights = strip_index_suffix(load_state_dict(str(hlc_path)))
  print(f"loaded base={len(base_weights)} tensors, hlc={len(hlc_weights)} tensors")

  exported = [export_merged_onnx(hlc_weights, base_weights, out_dir)]

  table = g1.actuator_table()
  default_q = g1.default_joint_pos()
  order = g1.JOINT_ORDER
  kp_vec = [table[name]["kp"] for name in order]
  effort_vec = [table[name]["effort"] for name in order]
  action_scale = exp_base.action_scale_from_world_model(model_dir, kp_vec, effort_vec)
  lower, upper = g1.joint_limits(repo / g1.G1_XML)

  beyond = yaml.safe_load((repo / exp_base.BEYONDMIMIC_YAML).read_text(encoding="utf-8"))
  if args.entry_pose == "mean":
    entry_pose = [
      round(float(v), 6) for v in base_weights["obs_normalizer._mean"].reshape(-1)[10:39]
    ]
    entry_pose_mode = "mean"
  else:
    entry_pose = [round(float(v), 6) for v in default_q]
    entry_pose_mode = "default"

  config = {
    "format": "supermimic_g1_gencoord_v1",
    "policy": {e["task"]: e["policy"] for e in exported},
    "step_dt": 0.02,
    "action_dim": ACTION_DIM,
    "action_scale_mode": exp_base.ACTION_SCALE_MODE,
    "action_scale": [round(v, 6) for v in action_scale],
    "rep_state_dim": REP_STATE_DIM,
    "rep_state_layout": ["z", "g_b", "v_b", "w_b", "qj", "vj"],
    "observation_dim": {e["task"]: e["obs_dim"] for e in exported},
    "goal_dim": {e["task"]: e["goal_dim"] for e in exported},
    "goal_layout": {"velocity": ["vx_b", "vy_b", "wz_b"]},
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
    "training_ranges": {
      "bucket": "hlc_full_90",
      "vx": [args.train_vx[0], args.train_vx[1]],
      "vy": [args.train_vy[0], args.train_vy[1]],
      "wz": [args.train_wz[0], args.train_wz[1]],
      "note": "Stateful HLC + frozen exp_sm_3 decoder merged single-graph policy",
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
    "checkpoint": hlc_path.name,
    "checkpoint_path": str(hlc_path),
    "checkpoint_sha256": exp_base.sha256(hlc_path),
    "base_actor_path": str(model_dir / "actor.pt"),
    "base_actor_sha256": exp_base.sha256(model_dir / "actor.pt"),
    "tasks": exported,
    "joint_order": "policy == MJCF == G1 SDK motor order (identity sdk_indices)",
    "action_scale": [round(v, 6) for v in action_scale],
    "normalizer_epsilon": NORMALIZER_EPS,
    "deploy_yaml_sha256": exp_base.sha256_text(params_dir / "deploy.yaml"),
  }
  (params_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

  worst = max(e["parity_max_abs_err"] for e in exported)
  print(f"\nwrote {out_dir}/{{params/deploy.yaml,params/manifest.json,exported/policy.onnx}}")
  if worst > 2e-4:
    print(f"[FAIL] parity {worst:.3e} exceeds 2e-4")
    return 1
  print(f"[PASS] parity {worst:.3e} <= 2e-4")
  return 0


if __name__ == "__main__":
  sys.exit(main())
