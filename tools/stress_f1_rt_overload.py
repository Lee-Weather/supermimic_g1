"""Offline 10 s Super29 RT stress tests. No hardware, recorded frames or external pushes.

Run from the repository root. For a new export pass --models <directory>
containing super_29.onnx and params.yaml, and choose a new --out directory.
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

import replay_f1_rt_deploy_sim as sim


@dataclass(frozen=True)
class Profile:
    leg: float = 1.0
    lumbar_pitch: float = 1.0
    ankle_ref_rad: float = 0.0
    foot_mu: float = 0.6
    contact_s: float | None = None
    pitch_bias_deg: float = 3.5
    pitch_only: bool = False

    def scales_leg_joint(self, name):
        if self.pitch_only:
            return name.endswith("_hip_pitch_joint")
        return "_hip_" in name or "_knee_" in name

    def apply(self, model, names):
        # Reduce transmitted generalized force AFTER limiting the nominal motor
        # command. This is a sensitivity model, not a motor calibration.
        for i, name in enumerate(names):
            assert model.actuator(i).name == "torque_" + name
            if self.scales_leg_joint(name):
                model.actuator_gear[i, 0] *= self.leg
            elif name == "lumbar_pitch_joint":
                model.actuator_gear[i, 0] *= self.lumbar_pitch
            elif name.endswith("_ankle_pitch_joint"):
                model.qpos0[model.joint(name).qposadr[0]] += self.ankle_ref_rad
        for i in range(model.ngeom):
            if sim.FOOT_GEOM_RE.fullmatch(model.geom(i).name):
                model.geom_friction[i, 0] = self.foot_mu
                if self.contact_s is not None:
                    model.geom_solref[i, 0] = self.contact_s
        if self.ankle_ref_rad:
            mujoco.mj_setConst(model, mujoco.MjData(model))


# Chosen by exploration on seed 42. All cases use the same RT handover,
# 2 ms inference delay, speed slew, protections and joint limits.
PROFILES = {
    "baseline": Profile(),
    "transmission_only": Profile(.58, .75),
    "ankle_only": Profile(ankle_ref_rad=.05),
    "combined": Profile(.58, .75, .05),
    "hard_contact": Profile(.60, .75, .04, 1.1, .01),
    "no_imu_bias": Profile(.58, .75, .05, pitch_bias_deg=0.0),
    "pitch_pair_only": Profile(.58, .75, .05, pitch_only=True),
    "nominal_waist": Profile(.58, 1., .05),
    "small_negative": Profile(.58, .75, -.01),
    "small_positive": Profile(.58, .75, .01),
}
# Keep waist, ground and IMU fixed across the grid. The leg=1 row is a
# matched control, distinct from baseline (which has nominal waist gains).
SWEEP = {
    f"leg{round(leg * 100):03d}_ank{round(ankle * 1000):+04d}": Profile(leg, .75, ankle)
    for leg in (.56, .58, .65, 1.)
    for ankle in (-.05, -.025, 0., .025, .05)
}
PROFILES.update(SWEEP)
OUT = sim.REPO / "czy/sm_exp/artifacts/rt_overload_20261212"


def resolve(version):
    path = Path(version)
    if path.is_dir():
        return path.name, path.resolve() / "super_29.onnx", path.resolve() / "params.yaml"
    cfg = yaml.safe_load(sim.RL_X1_YAML.read_text(encoding="utf-8"))
    return sim.resolve_super29_policy(cfg, version)


def run(case):
    version, profile, seed, out = case
    name, sim.POLICY_ONNX, sim.PARAMS_YAML = resolve(version)
    joints = yaml.safe_load(sim.PARAMS_YAML.read_text(encoding="utf-8"))["joints"]
    names = np.array([j["name"] for j in joints])
    hip = np.char.find(names, "_hip_") >= 0
    leg = hip | (np.char.find(names, "_knee_") >= 0)
    assert leg.sum() == 8
    lp = list(names).index("left_hip_pitch_joint")
    lr = list(names).index("left_hip_roll_joint")
    limits = np.array([j["effort_limit"] for j in joints])
    p = PROFILES[profile]
    cfg = sim.ScenarioConfig(name=name, title=name, use_gravity_filter=True,
        ankle_guard_enabled=True, use_tight_ankle_limits=True, forward_speed=.60,
        auto_return_stand=False, imu_pitch_bias_deg=p.pitch_bias_deg, seed=seed,
        policy_delay_ms=2, wait_s=5, forward_s=5, settle_s=0, post_hold_s=0)
    trace = []
    stem = out / f"{name}_{profile}_{seed}"
    path = stem.parent / (stem.name + ".csv")
    result, _ = sim.run_rt_scenario(cfg, render=False, torque_trace=trace,
                                    configure_model=p.apply, csv_path=path)
    ms, phase, vx, tilt, raw, actual = map(np.asarray, zip(*trace))
    if not (np.isfinite(raw).all() and np.isfinite(actual).all() and len(ms) == 10000):
        raise ValueError(f"Invalid trace for {stem}")
    stop = min([len(ms)] + [round((result[k] - cfg.pre_stand_s) * 1000)
                           for k in ("fault_time_s", "fall_time_s") if result[k] is not None])
    valid = ms < stop
    # Check our torque units and indexing against MuJoCo at every step.
    gains = np.array([p.leg if p.scales_leg_joint(n) else 1. for n in names[leg]])
    np.testing.assert_allclose(actual[:, leg], gains * np.clip(raw[:, leg], -limits[leg], limits[leg]),
                               atol=1e-7)
    np.savez_compressed(str(stem) + ".npz", ms=ms, cmd_vx=vx, tilt_deg=tilt, valid=valid,
                        joints=names[leg], demand_nm=raw[:, leg], applied_nm=actual[:, leg])
    with path.open(encoding="utf-8-sig") as fp:
        pitch = [float(r["filter_pitch_deg"]) for r in csv.DictReader(fp)
                 if 0 <= float(r["t_since_rt_s"]) < min(5, stop / 1000)]
    row = dict(model=name, profile=profile, seed=seed, valid_ms=stop, **asdict(p),
               fault=result["fault"], fell=result["fell"], wait_pitch_deg=max(pitch, default=None),
               mean_walk_vx=result["mean_forward_vx_mps"] if stop == len(ms) else None)
    for label, mask in (("wait", ms < 5000), ("ramp", (ms >= 5000) & (vx < .5999)),
                        ("walk", vx >= .5999)):
        ids = np.flatnonzero(valid & mask)
        row[label + "_ms"] = len(ids)
        if not len(ids):
            continue
        peak = np.abs(raw[ids][:, hip]).max(axis=1)
        demand = np.abs(raw[ids][:, leg])
        ti, ji = np.unravel_index(demand.argmax(), demand.shape)
        row[label + "_peak_joint"] = names[leg][ji]
        lp_abs = abs(raw[ids, lp])
        t = ids[lp_abs.argmax()]
        stats = dict(hip_max_nm=peak.max(), hip_p95_nm=np.quantile(peak, .95),
                     leg_max_nm=demand[ti, ji], leg_peak_ms=ms[ids[ti]],
                     leg_gt100_ms=np.any(demand > 100, axis=1).sum(),
                     leg_gt_limit_ms=np.any(demand > limits[leg], axis=1).sum(),
                     leg_applied_max_nm=np.abs(actual[ids][:, leg]).max(),
                     lp_peak_nm=lp_abs.max(), lp_peak_ms=ms[t], lp_applied_nm=abs(actual[t, lp]),
                     lp_gt100_ms=int(sum(lp_abs > 100)), lp_gt_limit_ms=int(sum(lp_abs > limits[lp])),
                     lr_peak_nm=abs(raw[ids, lr]).max(), tilt_deg=tilt[ids].max())
        row.update({f"{label}_{key}": round(float(val), 4) for key, val in stats.items()})
    row["flags"] = "|".join(screening_flags(row))
    return row


def screening_flags(row):
    """Retain the historical left-pitch flag, and check for redistribution to other axes."""
    flags = []
    if row["fault"] or row["fell"] or row["valid_ms"] < 10000 or not row["walk_ms"]:
        flags.append("incomplete")
    else:
        if row["mean_walk_vx"] < .45:
            flags.append("slow_walk")
        if row["walk_lp_gt100_ms"] > 0:
            flags.append("left_pitch_demand")
        for phase in ("wait", "ramp", "walk"):
            if row.get(phase + "_leg_gt100_ms", 0) > 0:
                flags.append(phase + "_leg_demand")
    return flags


def summarize(out):
    """Keep incomplete runs in denominators, but never treat missing torque as zero."""
    with (out / "summary.csv").open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    conditions = {}
    for row in rows:
        path = out / f"{row['model']}_{row['profile']}_{row['seed']}.csv"
        with path.open(encoding="utf-8-sig") as fp:
            pre = [r for r in csv.DictReader(fp) if float(r["t_since_rt_s"]) < 0]
        row["pre_fall"] = any(float(r["true_tilt_deg"]) > 55 or float(r["pelvis_z"]) < .35 for r in pre)
        row["pre_pitch"] = float(pre[-1]["pelvis_pitch_deg"])
        conditions.setdefault((row["model"], row["profile"]), []).append(row)
    grouped = []
    for (name, profile), group in conditions.items():
        ok = [r for r in group if not r["pre_fall"] and "incomplete" not in r["flags"]]
        base = group[0]
        result = dict(model=name, profile=profile, leg=base["leg"], ankle_ref_rad=base["ankle_ref_rad"],
                      total=len(group), pre_fall=sum(r["pre_fall"] for r in group),
                      pre_pitch_deg=round(float(np.mean([r["pre_pitch"] for r in group])), 2),
                      completed=len(ok), slow=sum("slow_walk" in r["flags"] for r in ok),
                      walk_lp_gt100=sum("left_pitch_demand" in r["flags"] for r in ok))
        for phase in ("wait", "ramp", "walk"):
            result[phase + "_leg_gt100"] = sum(float(r[phase + "_leg_gt100_ms"]) > 0 for r in ok)
        for key in ("walk_lp_peak_nm", "walk_leg_max_nm", "wait_leg_max_nm",
                    "walk_leg_gt100_ms", "mean_walk_vx"):
            values = [float(r[key]) for r in ok]
            result[key] = (round(float(np.mean(values)), 3) if key == "mean_walk_vx"
                           else max(values)) if values else None
        grouped.append(result)
    with (out / "by_condition.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["4.3", "4.4"])
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--profiles", nargs="+", choices=PROFILES, default=["combined", "hard_contact"])
    profiles.add_argument("--sweep", action="store_true",
                          help="Cross four output scales and five bilateral ankle pitch offsets")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 93, 101, 202, 303, 404, 505])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", action="store_true",
                        help="Exit 1 for incomplete tests, mean walking speed <0.45 m/s or hip/knee demand >100 Nm")
    args = parser.parse_args()
    if args.sweep:
        args.profiles = list(SWEEP)
    if args.out is None:
        args.out = OUT / ("range" if args.sweep else "paired")
    assets = [resolve(v) for v in args.models]
    if len({name for name, _, _ in assets}) != len(assets):
        parser.error("Model names must be unique")
    if len(set(args.profiles)) != len(args.profiles) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate profiles or seeds")
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = dict(profiles={p: asdict(PROFILES[p]) for p in args.profiles}, seeds=args.seeds,
                    mujoco=mujoco.__version__, delay_ms=2,
                    models={n: {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in (onnx, params)} for n, onnx, params in assets})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cases = [(m, p, seed, args.out) for m in args.models for p in args.profiles for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, cases))
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        fields = list(dict.fromkeys(key for r in rows for key in r))
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summarize(args.out)
    for name, _, _ in assets:
        for p in args.profiles:
            group = [r for r in rows if r["model"] == name and r["profile"] == p]
            ok = [r for r in group if r["valid_ms"] == 10000 and r["walk_ms"] > 0]
            print(name, p, "completed", len(ok), "/", len(group), "left hip pitch peaks (Nm)",
                  [round(r["walk_lp_peak_nm"], 1) for r in ok])
    if args.check:
        failures = [(r["model"], r["profile"], r["seed"], screening_flags(r))
                    for r in rows if screening_flags(r)]
        for failure in failures:
            print("REVIEW", *failure)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
