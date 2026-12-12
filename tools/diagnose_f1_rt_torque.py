"""Compare pre-limit hip PD demands with MuJoCo joint torques in offline RT runs."""
import csv
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import yaml
import replay_f1_rt_deploy_sim as sim

OUT = sim.REPO / "czy/sm_exp/artifacts/rt_torque_20261212"


def run(case):
    version, bias, seed, delay = case
    rl = yaml.safe_load(sim.RL_X1_YAML.read_text(encoding="utf-8"))
    _, sim.POLICY_ONNX, sim.PARAMS_YAML = sim.resolve_super29_policy(rl, version)
    joints = yaml.safe_load(sim.PARAMS_YAML.read_text(encoding="utf-8"))["joints"]
    names = np.array([j["name"] for j in joints])
    hip = np.array(["_hip_" in name for name in names])
    leg = np.array([any(x in name for x in ("_hip_", "_knee_", "_ankle_")) for name in names])
    limits = np.array([j["effort_limit"] for j in joints])
    cfg = sim.ScenarioConfig(name=version, title=version, use_gravity_filter=True,
        ankle_guard_enabled=True, use_tight_ankle_limits=True, forward_speed=0.60,
        auto_return_stand=False, imu_pitch_bias_deg=bias, seed=seed, policy_delay_ms=delay)
    trace = []
    result, _ = sim.run_rt_scenario(cfg, render=False, torque_trace=trace)
    ms, phase, vx, tilt, raw, actual = map(np.asarray, zip(*trace))
    assert np.isfinite(raw).all() and np.isfinite(actual).all()
    suffix = f"_delay{delay}ms" if delay else ""
    np.savez_compressed(OUT / f"v{version}_bias{bias}_seed{seed}{suffix}.npz", ms=ms,
        cmd_vx=vx, tilt_deg=tilt, demand_nm=raw[:,leg], applied_nm=actual[:,leg],
        joints=names[leg], limits_nm=limits[leg])
    rows = []
    for label, mask in (("wait", ms < 5000), ("ramp", (ms >= 5000) & (vx < .5999) & (ms < 10000)),
                        ("cruise", (vx >= .5999) & (ms < 10000)), ("stop", ms >= 10000)):
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        h = np.abs(raw[ids][:,hip])
        a = np.abs(actual[ids][:,hip])
        i,j = np.unravel_index(h.argmax(), h.shape)
        rows.append(dict(version=version, bias_deg=bias, seed=seed, delay_ms=delay, segment=label,
            samples_ms=len(ids), peak_hip=names[hip][j], time_ms=ms[ids[i]],
            hip_demand_nm=round(h.max(),3), hip_applied_nm=round(a.max(),3),
            hip_over_limit_ms=int(np.any(h > limits[hip], axis=1).sum()),
            left_pitch_nm=round(h[:,names[hip]=="left_hip_pitch_joint"].max(),3),
            left_roll_nm=round(h[:,names[hip]=="left_hip_roll_joint"].max(),3),
            leg_applied_nm=round(np.abs(actual[ids][:,leg]).max(),3),
            tilt_deg=round(tilt[ids].max(),3), fell=result["fell"], fault=result["fault"]))
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    cases = list(product(("4.3","4.4"), (0.,3.5), (17,42,93), (0,)))
    cases.extend(product(("4.3","4.4"), (0.,3.5), (42,), (2,5)))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [row for batch in pool.map(run, cases) for row in batch]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["segment"] == "cruise":
            print(r)
