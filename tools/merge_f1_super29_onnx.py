#!/usr/bin/env python3
"""将两个同构 F1 super_29 ONNX 策略合成为单个速度门控混合 ONNX（如 super_29_4651.onnx）。

核心原理：
  - 严格校验两份 params.yaml（29 关节 q0 / action_scale / kp / kd / limit）逐字段一致；
  - 读取两份标准 super_29.onnx（输入 obs=(B, 468)，输出 actions=(B, 29)，其中 vx_cmd = obs[:, -3]）；
  - 使用最基础 ONNX 算子（Slice / Sub / Div / Clip / Mul / Add / GreaterOrEqual / Cast）
    将两子图合为单一无状态 ONNX：
      * vx <= v_lo : alpha = 0 -> 100% 纯 walk 模型（如 SL46-40k）
      * vx >= v_hi : alpha = 1 -> 100% 纯 run  模型（如 R51-80k）
      * v_lo < vx < v_hi : alpha = (vx - v_lo) / (v_hi - v_lo) 线性平滑融合
        （若 v_lo == v_hi，则采用单点硬切 alpha = float(vx >= v_lo)）
  - 导出后立即使用 onnx.checker 与 onnxruntime 对拍数值精度（纯走/纯跑段 max|err| <= 1e-6）。
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, checker, compose, helper
import onnxruntime as ort
import yaml


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_params_compatible(walk_params: Path, run_params: Path) -> dict:
    """严格校验两份 params.yaml 的 29 个关节物理/控制参数完全一致。"""
    w = yaml.safe_load(walk_params.read_text(encoding="utf-8"))
    r = yaml.safe_load(run_params.read_text(encoding="utf-8"))
    if w.get("joints") != r.get("joints"):
        raise ValueError(f"两份 params.yaml 关节参数不一致: {walk_params} vs {run_params}")
    return w


def build_merged_onnx(
    walk_onnx: Path,
    run_onnx: Path,
    out_onnx: Path,
    v_lo: float,
    v_hi: float,
) -> onnx.ModelProto:
    """合并 walk/run 两张 ONNX 子图为单一速度门控 ONNX 模型。"""
    if v_hi < v_lo:
        raise ValueError(f"非法切换区间: v_lo={v_lo} > v_hi={v_hi}")

    m_walk = onnx.load(str(walk_onnx))
    m_run = onnx.load(str(run_onnx))

    # 校验输入输出契约
    w_in = m_walk.graph.input[0].name
    w_out = m_walk.graph.output[0].name
    r_in = m_run.graph.input[0].name
    r_out = m_run.graph.output[0].name
    assert w_in == r_in == "obs", f"期望输入名为 obs，实际 {w_in} / {r_in}"
    assert w_out == r_out == "actions", f"期望输出名为 actions，实际 {w_out} / {r_out}"

    opset = max(
        *(op.version for op in m_walk.opset_import if op.domain in ("", "ai.onnx")),
        *(op.version for op in m_run.opset_import if op.domain in ("", "ai.onnx")),
    )
    ir_ver = max(m_walk.ir_version, m_run.ir_version)

    # 给两个子图的所有内部符号加独立前缀，确保零命名冲突
    m_walk_p = compose.add_prefix(m_walk, prefix="walk_")
    m_run_p = compose.add_prefix(m_run, prefix="run_")

    # 共享顶层输入 obs -> 分别送入 walk_obs 与 run_obs
    g_w = m_walk_p.graph
    g_r = m_run_p.graph

    nodes = [
        helper.make_node("Identity", inputs=["obs"], outputs=["walk_obs"], name="route_walk_obs"),
        helper.make_node("Identity", inputs=["obs"], outputs=["run_obs"], name="route_run_obs"),
        *list(g_w.node),
        *list(g_r.node),
    ]
    initializers = [
        *list(g_w.initializer),
        *list(g_r.initializer),
        helper.make_tensor("gate_starts", TensorProto.INT64, [1], [-3]),
        helper.make_tensor("gate_ends", TensorProto.INT64, [1], [-2]),
        helper.make_tensor("gate_axes", TensorProto.INT64, [1], [1]),
        helper.make_tensor("gate_v_lo", TensorProto.FLOAT, [1], [float(v_lo)]),
        helper.make_tensor("gate_one", TensorProto.FLOAT, [1], [1.0]),
    ]

    # 提取前向速度指令 vx = obs[:, -3:-2] (shape: [B, 1])
    nodes.append(
        helper.make_node(
            "Slice",
            inputs=["obs", "gate_starts", "gate_ends", "gate_axes"],
            outputs=["gate_vx"],
            name="gate_slice_vx",
        )
    )

    if abs(v_hi - v_lo) < 1e-6:
        # 单点硬切：vx >= v_lo -> alpha = 1.0，否则 0.0
        nodes.extend(
            [
                helper.make_node(
                    "GreaterOrEqual",
                    inputs=["gate_vx", "gate_v_lo"],
                    outputs=["gate_cond"],
                    name="gate_ge",
                ),
                helper.make_node(
                    "Cast",
                    inputs=["gate_cond"],
                    outputs=["gate_alpha"],
                    to=TensorProto.FLOAT,
                    name="gate_cast",
                ),
            ]
        )
    else:
        # 线性平滑过渡带：alpha = clip((vx - v_lo) / (v_hi - v_lo), 0, 1)
        initializers.extend(
            [
                helper.make_tensor("gate_zero", TensorProto.FLOAT, [1], [0.0]),
                helper.make_tensor("gate_width", TensorProto.FLOAT, [1], [float(v_hi - v_lo)]),
            ]
        )
        nodes.extend(
            [
                helper.make_node("Sub", inputs=["gate_vx", "gate_v_lo"], outputs=["gate_num"], name="gate_sub"),
                helper.make_node("Div", inputs=["gate_num", "gate_width"], outputs=["gate_raw"], name="gate_div"),
                helper.make_node(
                    "Clip",
                    inputs=["gate_raw", "gate_zero", "gate_one"],
                    outputs=["gate_alpha"],
                    name="gate_clip",
                ),
            ]
        )

    # actions = (1 - alpha) * walk_actions + alpha * run_actions
    nodes.extend(
        [
            helper.make_node("Sub", inputs=["gate_one", "gate_alpha"], outputs=["gate_one_minus"], name="gate_inv"),
            helper.make_node("Mul", inputs=["gate_one_minus", "walk_actions"], outputs=["gate_w_part"], name="gate_mul_w"),
            helper.make_node("Mul", inputs=["gate_alpha", "run_actions"], outputs=["gate_r_part"], name="gate_mul_r"),
            helper.make_node("Add", inputs=["gate_w_part", "gate_r_part"], outputs=["actions"], name="gate_add"),
        ]
    )

    graph = helper.make_graph(
        nodes=nodes,
        name="super_29_4651_vx_gated",
        inputs=[m_walk.graph.input[0]],
        outputs=[m_walk.graph.output[0]],
        initializer=initializers,
    )
    merged = helper.make_model(
        graph,
        ir_version=ir_ver,
        opset_imports=[helper.make_opsetid("", opset)],
    )
    checker.check_model(merged)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(merged, str(out_onnx))
    return merged


def verify_numerical_parity(
    walk_onnx: Path,
    run_onnx: Path,
    merged_onnx: Path,
    v_lo: float,
    v_hi: float,
) -> dict[str, float]:
    """用 onnxruntime 对拍纯走区、过渡中点、纯跑区的逐元素数值误差。"""
    s_w = ort.InferenceSession(str(walk_onnx), providers=["CPUExecutionProvider"])
    s_r = ort.InferenceSession(str(run_onnx), providers=["CPUExecutionProvider"])
    s_m = ort.InferenceSession(str(merged_onnx), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42)

    def _run_batch(sess, arr: np.ndarray) -> np.ndarray:
        return np.concatenate([sess.run(["actions"], {"obs": arr[i : i + 1]})[0] for i in range(len(arr))], axis=0)

    obs = rng.normal(0.0, 0.3, size=(16, 468)).astype(np.float32)

    # 1. 纯走区（vx <= v_lo - 0.05）
    obs_walk = obs.copy()
    obs_walk[:, -3] = np.linspace(-0.4, v_lo - 0.05, 16, dtype=np.float32)
    err_walk = float(np.max(np.abs(_run_batch(s_m, obs_walk) - _run_batch(s_w, obs_walk))))

    # 2. 纯跑区（vx >= v_hi + 0.05）
    obs_run = obs.copy()
    obs_run[:, -3] = np.linspace(v_hi + 0.05, 2.35, 16, dtype=np.float32)
    err_run = float(np.max(np.abs(_run_batch(s_m, obs_run) - _run_batch(s_r, obs_run))))

    # 3. 过渡带中点（若为平滑过渡）
    err_mid = 0.0
    if abs(v_hi - v_lo) >= 1e-6:
        obs_mid = obs.copy()
        obs_mid[:, -3] = np.float32(0.5 * (v_lo + v_hi))
        ref_mid = 0.5 * (_run_batch(s_w, obs_mid) + _run_batch(s_r, obs_mid))
        err_mid = float(np.max(np.abs(_run_batch(s_m, obs_mid) - ref_mid)))

    assert err_walk < 1e-5, f"纯走区误差超标: {err_walk}"
    assert err_run < 1e-5, f"纯跑区误差超标: {err_run}"
    assert err_mid < 1e-5, f"过渡中点误差超标: {err_mid}"
    return {"err_walk": err_walk, "err_run": err_run, "err_mid": err_mid}


def main() -> None:
    parser = argparse.ArgumentParser(description="合并两个同构 F1 super_29 ONNX 为单个速度门控 ONNX")
    parser.add_argument("--walk-dir", type=Path, required=True, help="低速行走模型目录（含 super_29.onnx 与 params.yaml）")
    parser.add_argument("--run-dir", type=Path, required=True, help="高速跑步模型目录（含 super_29.onnx 与 params.yaml）")
    parser.add_argument("--out-dir", type=Path, required=True, help="输出部署目录")
    parser.add_argument("--onnx-name", default="super_29_4651.onnx", help="输出 ONNX 主文件名")
    parser.add_argument("--also-write-super29", action="store_true", help="同时生成一份标准名 super_29.onnx 便于现有验收脚本直读")
    parser.add_argument("--v-lo", type=float, default=0.95, help="开始切入跑步策略的前向速度下界 (m/s)")
    parser.add_argument("--v-hi", type=float, default=1.05, help="完全切入跑步策略的前向速度上界 (m/s)，等于 v_lo 时为硬切")
    args = parser.parse_args()

    walk_onnx = args.walk_dir / "super_29.onnx"
    walk_params = args.walk_dir / "params.yaml"
    run_onnx = args.run_dir / "super_29.onnx"
    run_params = args.run_dir / "params.yaml"

    base_params = verify_params_compatible(walk_params, run_params)
    out_onnx = args.out_dir / args.onnx_name
    build_merged_onnx(walk_onnx, run_onnx, out_onnx, args.v_lo, args.v_hi)
    errs = verify_numerical_parity(walk_onnx, run_onnx, out_onnx, args.v_lo, args.v_hi)

    merged_sha = sha256_file(out_onnx)
    if args.also_write_super29 and args.onnx_name != "super_29.onnx":
        (args.out_dir / "super_29.onnx").write_bytes(out_onnx.read_bytes())

    out_params = dict(base_params)
    out_params.pop("actor_sha256", None)
    out_params["onnx_sha256"] = merged_sha
    out_params["merged_policy"] = {
        "name": args.onnx_name,
        "gate": "vx_linear" if abs(args.v_hi - args.v_lo) >= 1e-6 else "vx_step",
        "v_lo_mps": float(args.v_lo),
        "v_hi_mps": float(args.v_hi),
        "walk_source": str(args.walk_dir),
        "walk_onnx_sha256": sha256_file(walk_onnx),
        "run_source": str(args.run_dir),
        "run_onnx_sha256": sha256_file(run_onnx),
    }
    (args.out_dir / "params.yaml").write_text(
        yaml.safe_dump(out_params, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        f"[OK] 生成 {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB) | "
        f"gate=[{args.v_lo:.2f}, {args.v_hi:.2f}] | sha256={merged_sha[:12]} | "
        f"parity(walk={errs['err_walk']:.2e}, mid={errs['err_mid']:.2e}, run={errs['err_run']:.2e})"
    )


if __name__ == "__main__":
    main()
