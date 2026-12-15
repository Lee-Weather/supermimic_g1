#!/usr/bin/env python3
"""exp_sm_f1_5 走跑一体（0 -> 2.3 m/s）专项离线验收脚本。

严格复用 eval_f1_45_acceptance.py 的 1 kHz MuJoCo + 50 Hz ONNX（2 ms 延迟）+
门控 Mahony 重力滤波 + 1 kHz 并联脚踝软墙与单电机映射链路，新增 8 项跑步专项工况：
  1. run_1p5_15s         : 标称 +3.5°, wait 5s -> 1.50 m/s 10s -> settle 5s
  2. run_2p0_15s         : 标称 +3.5°, wait 5s -> 2.00 m/s 10s -> settle 5s
  3. run_2p3_10s         : 标称 +3.5°, wait 5s -> 2.30 m/s 8s -> settle 5s
  4. walk_run_stop_chain : 标称 +3.5°, 0 -> 0.6 -> 1.5 -> 2.0 -> 0.6 -> 0 连续切换与刹停
  5. run_turn_left       : 标称 0°, vx=1.50, wz=+0.60 跑中左转 8s
  6. run_turn_right      : 标称 0°, vx=1.50, wz=-0.60 跑中右转 8s
  7. run_stress_1p6_hard : 1.60 m/s + hard_contact（0.60 出力 / 0.75 腰 / +0.04 踝 / mu=1.1 / 10ms / +3.5°）
  8. run_stress_1p8_comb : 1.80 m/s + combined（0.58 出力 / 0.75 腰 / +0.05 踝 / +3.5°）

并额外统计跑步阶段真实双脚腾空相占比（flight_ratio：左右脚底碰撞网格同时 > 15 mm 的时间占比）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import eval_f1_45_acceptance as ev  # noqa: E402

_ORIG_CATALOG = ev.build_scenario_catalog

RUN_SCENARIOS = (
    "run_1p2_15s",
    "run_1p5_15s",
    "run_2p0_15s",
    "run_2p3_10s",
    "walk_run_stop_chain",
    "run_turn_left",
    "run_turn_right",
    "run_stress_1p6_hard",
    "run_stress_1p8_comb",
)


def build_run_catalog() -> dict[str, ev.ScenarioSpec]:
    """在 4.5 基准工况目录上扩展 9 项 5.0/5.1 跑步专项工况（跑步斜坡统一 1.0 m/s²）。"""
    cat = _ORIG_CATALOG()
    cat["run_1p2_15s"] = ev.ScenarioSpec(
        name="run_1p2_15s",
        kind="fast_walk",
        profile="nominal_3p5deg",
        segments=(
            ev.Segment("wait", 5.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 10.0, (1.20, 0.0, 0.0)),
            ev.Segment("settle", 5.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_1p5_15s"] = ev.ScenarioSpec(
        name="run_1p5_15s",
        kind="fast_walk",
        profile="nominal_3p5deg",
        segments=(
            ev.Segment("wait", 5.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 10.0, (1.50, 0.0, 0.0)),
            ev.Segment("settle", 5.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_2p0_15s"] = ev.ScenarioSpec(
        name="run_2p0_15s",
        kind="fast_walk",
        profile="nominal_3p5deg",
        segments=(
            ev.Segment("wait", 5.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 10.0, (2.00, 0.0, 0.0)),
            ev.Segment("settle", 5.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_2p3_10s"] = ev.ScenarioSpec(
        name="run_2p3_10s",
        kind="fast_walk",
        profile="nominal_3p5deg",
        segments=(
            ev.Segment("wait", 5.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 8.0, (2.30, 0.0, 0.0)),
            ev.Segment("settle", 5.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["walk_run_stop_chain"] = ev.ScenarioSpec(
        name="walk_run_stop_chain",
        kind="fast_walk",
        profile="nominal_3p5deg",
        segments=(
            ev.Segment("wait", 3.0, (0.0, 0.0, 0.0)),
            ev.Segment("walk_in", 4.0, (0.60, 0.0, 0.0)),
            ev.Segment("run_mid", 5.0, (1.50, 0.0, 0.0)),
            ev.Segment("forward", 5.0, (2.00, 0.0, 0.0)),
            ev.Segment("walk_out", 4.0, (0.60, 0.0, 0.0)),
            ev.Segment("settle", 6.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_turn_left"] = ev.ScenarioSpec(
        name="run_turn_left",
        kind="omni",
        profile="nominal_0deg",
        segments=(
            ev.Segment("wait", 2.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 8.0, (1.50, 0.0, 0.60)),
            ev.Segment("settle", 4.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_turn_right"] = ev.ScenarioSpec(
        name="run_turn_right",
        kind="omni",
        profile="nominal_0deg",
        segments=(
            ev.Segment("wait", 2.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 8.0, (1.50, 0.0, -0.60)),
            ev.Segment("settle", 4.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_stress_1p6_hard"] = ev.ScenarioSpec(
        name="run_stress_1p6_hard",
        kind="stress",
        profile="hard_contact",
        segments=(
            ev.Segment("wait", 5.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 6.0, (1.60, 0.0, 0.0)),
            ev.Segment("settle", 5.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    cat["run_stress_1p8_comb"] = ev.ScenarioSpec(
        name="run_stress_1p8_comb",
        kind="stress",
        profile="combined",
        segments=(
            ev.Segment("wait", 5.0, (0.0, 0.0, 0.0)),
            ev.Segment("forward", 6.0, (1.80, 0.0, 0.0)),
            ev.Segment("settle", 5.0, (0.0, 0.0, 0.0)),
        ),
        forward_limit=2.40,
        cmd_slew_x=1.00,
    )
    return cat


ev.build_scenario_catalog = build_run_catalog


def _worker(args):
    ev.build_scenario_catalog = build_run_catalog
    return ev.run_single_evaluation(args)


def main() -> None:
    parser = argparse.ArgumentParser(description="exp_sm_f1_5 跑步专项 8 项离线验收")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--scenarios", nargs="+", choices=list(RUN_SCENARIOS), default=list(RUN_SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[17])
    parser.add_argument("--policy-delay-ms", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--record-videos", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    export_cache = args.out / "_exported_models"
    assets = [ev.resolve_model_asset(m, export_cache) for m in args.models]
    catalog = build_run_catalog()

    manifest = {
        "scenarios": {s: asdict(catalog[s]) for s in args.scenarios},
        "seeds": args.seeds,
        "policy_delay_ms": args.policy_delay_ms,
        "mujoco_version": mujoco.__version__,
        "models": {
            n: {
                "onnx": str(op),
                "params": str(pp),
                "onnx_sha256": hashlib.sha256(op.read_bytes()).hexdigest(),
            }
            for n, op, pp in assets
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    tasks = [
        (name, str(op), str(pp), sc, sd, args.policy_delay_ms, str(args.out), args.record_videos)
        for name, op, pp in assets
        for sc in args.scenarios
        for sd in args.seeds
    ]
    t0 = time.time()
    print(f"[eval50] 启动跑步专项验收：{len(assets)} 模型 × {len(args.scenarios)} 工况 = {len(tasks)} 场", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        rows = list(pool.map(_worker, tasks))

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# exp_sm_f1_5/5.1 跑步专项离线验收报告",
        "",
        "| 模型 | 工况 | 完成 | 稳态vx(m/s) | 稳态腾空(%) | 双脚同离地峰(mm) | 骨盆/上身/腰(°) | 八髋膝需求峰/P95(Nm) | 超100ms | 超130ms | 踝单电机峰(Nm) | 腰部峰(Nm) | 故障/保护 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ok = "OK" if r["completed"] else ("PRE" if r["pre_fall"] else "FAIL")
        vx = r.get("steady_mean_vx_mps") if r.get("steady_mean_vx_mps") is not None else r.get("mean_forward_vx_mps", "-")
        flt_pct = r.get("steady_flight_pct", r.get("flight_pct", 0))
        sole_mm = r.get("steady_max_both_sole_mm") or r.get("max_both_sole_mm", 0)
        ang = f"{r.get('max_pelvis_tilt_deg','-')} / {r.get('max_torso_pitch_true_deg','-')} / {r.get('max_lumbar_pitch_deg','-')}"
        ld = f"{r.get('leg8_demand_max_nm','-')} / {r.get('leg8_demand_p95_nm','-')}"
        flt = str(r.get("fault") or ("fell" if r.get("fell") else "-"))
        lines.append(
            f"| `{r['model']}` | `{r['scenario']}` | {ok} | {vx} | {flt_pct} | {sole_mm} | {ang} | {ld} | {r.get('leg8_gt100_ms', 0)} | {r.get('leg8_gt_limit_ms', 0)} | {r.get('ankle_motor_demand_max_nm', '-')} | {r.get('lumbar_demand_max_nm', '-')} | {flt} |"
        )
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[eval50] 完成！耗时 {time.time() - t0:.1f}s -> {args.out / 'report.md'}", flush=True)
    for l in lines[2:]:
        print(l)


if __name__ == "__main__":
    main()
