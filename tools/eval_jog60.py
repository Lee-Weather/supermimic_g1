"""1 kHz F1 in-place mode test. Uses the RT simulator without changing deployed policy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from replay_f1_rt_deploy_sim import ScenarioConfig, run_rt_scenario


def metrics(trace):
    start = next((t for t, p, *_ in trace if p == "FORWARD"), None)
    if start is None:
        return {"complete": False}
    part = [
        r for r in trace if start + 3000 <= r[0] < start + 33000 and r[1] == "FORWARD"
    ]
    if len(part) != 30000:
        return {"complete": False}
    masks = np.array([r[2] for r in part])
    xy = np.array([r[3:5] for r in part])
    edges = np.flatnonzero(np.diff(np.r_[False, masks == 0, False])).reshape(-1, 2)
    events = [
        j - i
        for i, j in edges
        if i
        and j < len(masks)
        and j - i >= 20
        and (masks[i - 1], masks[j]) in ((1, 2), (2, 1))
    ]
    single = masks[(masks == 1) | (masks == 2)]
    swaps = np.count_nonzero(np.diff(single))
    return dict(
        complete=True,
        valid_air_pct=sum(events) / 300,
        swaps=int(swaps),
        cadence=swaps / 30,
        continuity=len(events) / max(1, swaps),
        drift_m=float(np.linalg.norm(xy - xy[0], axis=1).max()),
        double_support_pct=float(np.mean(masks == 3) * 100),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505]
    )
    args = parser.parse_args()
    out = args.bundle / "sim"
    out.mkdir(exist_ok=True)
    for seed in args.seeds:
        trace = []
        cfg = ScenarioConfig(
            "jog60",
            "Jog in place",
            True,
            True,
            True,
            0.0,
            False,
            seed=seed,
            wait_s=5.0,
            forward_s=34.0,
            settle_s=6.0,
            post_hold_s=0.0,
        )
        stats, _ = run_rt_scenario(
            cfg, render=False, jog_bundle=args.bundle, jog_trace=trace
        )
        with (out / f"contact_{seed}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["ms", "phase", "contact_mask", "x", "y", "tilt_deg", "max_joint_Nm"]
            )
            writer.writerows(trace)
        stats["jog"] = metrics(trace)
        stats["jog"]["seed"] = seed
        stats["jog"]["stable"] = not stats["fell"] and stats["fault"] is None
        (out / f"summary_{seed}.json").write_text(
            json.dumps(stats, indent=2), encoding="utf8"
        )
        print(stats["jog"], flush=True)


if __name__ == "__main__":
    main()
