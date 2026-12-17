"""CPU contract tests for exp_sm_f1_6.1 (dataset, rewards, curriculum, scratch)."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "supermimic/src"),
    str(ROOT / "mjlab_research/src/mjlab/utils"),
]
from check_f1_motion_dataset import DEFAULT_MODEL, Sole
from forward_kinematics import ForwardKinematics
from supermimic.jog60_data import balance, labels, reset_table

events = ModuleType("mjlab.managers.event_manager")
events.requires_model_fields = lambda *names: lambda fn: fn


class EventTermCfg:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


events.EventTermCfg = EventTermCfg
with patch.dict(sys.modules, {"mjlab.managers.event_manager": events}):
    from supermimic.f46 import Walk46
    from supermimic.f61 import (
        FLIGHT_LIN,
        FLIGHT_QUAD,
        GROUPS,
        LR_SCHEDULE,
        SWING_LIN,
        SWING_QUAD,
        SWING_TARGET_MAX,
        OutputSpec61,
        Jog61,
        actor_lr_for,
        configure,
        freeze_velocity_normalizer,
        reset_table_61,
        start_left_lift_clips,
    )


@dataclass
class VelocityCfg:
    command_noise: tuple[float, float, float] = (0.5, 0.5, 0.5)
    run_mode: bool = False


@dataclass
class TasksCfg:
    velocity: VelocityCfg = field(default_factory=VelocityCfg)


def load_motion():
    p = ROOT / "datasets/jog_inplace_v0.2/packed"

    def field(name):
        return torch.from_numpy(np.load(p / (name + ".npy")))

    fields = [
        field(k)
        for k in (
            "root_pos_w",
            "root_quat_w",
            "joint_pos",
            "root_lin_vel_w",
            "root_ang_vel_w",
            "joint_vel",
        )
    ]
    with np.load(p / "jog_labels.npz") as a:
        names = a["names"].tolist()
    sole = Sole(DEFAULT_MODEL)
    m = sole.model
    rows = [0] + [
        m.body(side + "_ankle_roll_link").id - 1 for side in ("left", "right")
    ]
    fk = ForwardKinematics(
        m, torch.arange(1, m.nbody), torch.arange(7, 36), torch.tensor(rows)
    )
    motion = SimpleNamespace(
        fk=fk,
        root_pos_w=fields[0],
        root_quat_w=fields[1],
        joint_pos=fields[2],
        root_lin_vel_w=fields[3],
        root_ang_vel_w=fields[4],
        joint_vel=fields[5],
        motion_ends=field("motion_ends"),
        motion_names=names,
        body_state=lambda ix: fk(*(v[ix] for v in fields)),
    )
    return p, sole, fields, motion


def test_dataset_contract():
    p, sole, fields, motion = load_motion()
    phase, source, support, gate = labels(p, motion)
    assert len(motion.motion_names) == 40
    assert int(phase.shape[0]) == 31422
    assert not motion.jog_commands[:, :3].any()
    assert torch.equal(
        motion.jog_commands[:, 3], ((phase == 1) | (phase == 2)).float()
    )
    assert not gate[motion.jog_commands[:, 3].bool()].any()
    assert not set(source.tolist()).intersection({8, 19, 20, 25})
    # Reject calibration T-poses in either the initial or final hold.
    still = phase == 0
    assert support[still].all()
    for side in ("left", "right"):
        col = motion.fk.joint_names.index(side + "_shoulder_roll_joint")
        assert fields[2][still, col].abs().max() < np.deg2rad(30)
    # Every clip has all four phases in order.
    for clip in torch.tensor_split(phase, motion.motion_ends[:-1].long()):
        assert torch.unique_consecutive(clip).tolist() == [0, 1, 2, 3, 0]
    # Left/right support symmetry from mirrored clips.
    names = motion.motion_names
    phase0_max_diff = 0.0
    for i, name in enumerate(names):
        if not name.endswith("m"):
            continue
        j = names.index(name[:-1])
        s, e = int(motion.motion_ends[i - 1] if i else 0), int(motion.motion_ends[i])
        os, oe = int(motion.motion_ends[j - 1] if j else 0), int(motion.motion_ends[j])
        assert e - s == oe - os
        torch.testing.assert_close(support[s:e], support[os:oe].flip(-1))
        torch.testing.assert_close(phase[s:e], phase[os:oe])
        torch.testing.assert_close(gate[s:e], gate[os:oe])
        stand = (phase[s:e] == 0).nonzero().flatten()
        stand0 = (phase[os:oe] == 0).nonzero().flatten()
        phase0_max_diff = max(
            phase0_max_diff,
            float((fields[2][s:e][stand] - fields[2][os:oe][stand0]).abs().max()),
        )
    assert phase0_max_diff < 1e-6, phase0_max_diff
    assert bool(support[:, 0].sum() == support[:, 1].sum())
    # Hysteresis / clearance / ankle clamp checks.
    m = sole.model
    q = torch.cat(fields[:3], 1).numpy()
    h = np.empty((len(q), 2))
    com = np.empty(len(q))
    for i, x in enumerate(q):
        sole.data.qpos[:] = x
        mj.mj_fwdPosition(m, sole.data)
        z = [
            np.min(v @ sole.data.geom_xmat[g].reshape(3, 3).T[:, 2] + sole.data.geom_xpos[g, 2])
            for g, v in sole.parts
        ]
        h[i] = np.min(np.reshape(z, (2, 2)), axis=1)
        com[i] = sole.data.subtree_com[0, 2]
    steady = (phase == 2).numpy()
    air = ~support.any(1).numpy()
    clear = h.min(1)
    assert 18.0 <= np.median(clear[steady & air]) * 1000 <= 22.0
    assert np.percentile(clear[steady & air], 90) * 1000 < 22.1
    assert np.percentile(clear[steady & air], 10) * 1000 > 10.0
    # Every steady air event is four frames (80 ms sampled, 100 ms ballistic).
    block_lengths = []
    ratios = []
    for clip_phase, clip_air in zip(
        torch.tensor_split(phase, motion.motion_ends[:-1].long()),
        torch.tensor_split(torch.from_numpy(air), motion.motion_ends[:-1].long()),
    ):
        st = (clip_phase == 2).numpy()
        a = clip_air.numpy() & st
        ratios.append(float(a.sum() / max(1, st.sum())))
        d = np.diff(np.r_[0, a.astype(int), 0])
        block_lengths.extend((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist())
    assert set(block_lengths) == {4}, sorted(set(block_lengths))
    assert 0.18 <= float(np.mean(ratios)) <= 0.25, float(np.mean(ratios))
    # Ballistic COM parabola on internal air frames: az == -9.81 m/s^2.
    az = np.diff(com, 2) / 0.02**2
    inner = air[1:-1] & air[:-2] & air[2:] & steady[1:-1] & steady[:-2] & steady[2:]
    assert inner.sum() > 800
    assert abs(float(np.median(az[inner])) + 9.81) < 0.05, np.median(az[inner])
    assert float(np.percentile(az[inner], 95)) < -9.5, np.percentile(az[inner], 95)
    # Ankle pitch clamped to the deployment-safe range.
    for side in ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
        k = motion.fk.joint_names.index(side)
        assert float(fields[2][:, k].min()) >= -0.44 - 1e-6
        assert float(fields[2][:, k].max()) <= 0.48 + 1e-6
    print(
        "PASS dataset clips=40 frames=31422 air_ratio",
        round(float(air[steady].mean()), 3),
        "air_median_mm",
        round(float(np.median(clear[steady & air]) * 1000), 2),
        "blocks",
        sorted(set(block_lengths)),
        "COM_az",
        round(float(np.median(az[inner])), 3),
        "stand_mirror_diff",
        phase0_max_diff,
    )


def test_reset_sampler():
    p, _, _, motion = load_motion()
    phase, source, support, gate = labels(p, motion)
    bins = len(phase) // 10 + 1
    groups, targets, phases = reset_table_61(phase, source, support, bins, motion.motion_ends)
    left_clips = start_left_lift_clips(phase, support, motion.motion_ends)
    assert int(left_clips.sum()) == 20 and len(left_clips) == 40
    bounds = torch.arange(bins + 1) * (len(phase) - 2) // bins
    lo, hi = bounds[:-1], bounds[1:] - 1
    ends = motion.motion_ends.long()[None, :]
    unsafe = ((lo[:, None] < ends) & (hi[:, None] + 20 >= ends)).any(1)
    clip = torch.searchsorted(motion.motion_ends, lo, right=True)
    starts = torch.cat([motion.motion_ends.new_zeros(1), motion.motion_ends[:-1]])
    is_pre_start = (phase[lo] == 0) & (lo < starts[clip] + 120)
    sym_ok = (~((phase[lo] == 1) | is_pre_start)) | left_clips[clip]
    valid = groups.bool().any(1)
    assert not valid[unsafe].any()
    assert not valid[~sym_ok].any()
    assert torch.equal(valid, ~unsafe & (phase[lo] == phase[hi]) & sym_ok)
    # 起跑段（phase==1）100% 为先抬左脚 clip，稳态（phase==2）保持全量 40 条左右平衡
    assert left_clips[clip[valid & (phase[lo] == 1)]].all()
    assert not left_clips[clip[valid & (phase[lo] == 2)]].all()
    for t, expected in zip(
        targets,
        [[0.15, 0.15, 0.55, 0.15], [0.1, 0.1, 0.7, 0.1], [0.15, 0.2, 0.45, 0.2]],
    ):
        probs = balance(torch.rand(len(groups)), groups, t)
        assert not probs[unsafe].any()
        assert not probs[~sym_ok].any()
        total = torch.zeros(4).scatter_add_(0, phases, probs)
        torch.testing.assert_close(total, torch.tensor(expected), atol=1e-6, rtol=0)
        torch.testing.assert_close(groups.T @ probs, t, atol=1e-6, rtol=0)
    print("PASS reset sampler (start symmetry broken) valid bins", int(valid.sum()), "unsafe admitted", int(valid[unsafe].sum()))


def make_penalty_obj(m, motion, p):
    jog = Jog61.__new__(Jog61)
    jog.feet = [1, 2]
    jog.labels, _, jog.support, jog.gate = labels(p, motion)
    jog.gate = jog.gate.float()
    jog.forward = jog.labels != 0
    jog.init_geometry(m, motion)
    return jog


def test_geometry_and_rewards():
    p, sole, fields, motion = load_motion()
    m = sole.model
    jog = make_penalty_obj(m, motion, p)
    q = torch.cat(fields[:3], 1).numpy()
    actual = np.empty((len(q), 2))
    for i, x in enumerate(q):
        sole.data.qpos[:] = x
        mj.mj_fwdPosition(m, sole.data)
        z = [
            np.min(v @ sole.data.geom_xmat[g].reshape(3, 3).T[:, 2] + sole.data.geom_xpos[g, 2])
            for g, v in sole.parts
        ]
        actual[i] = np.min(np.reshape(z, (2, 2)), axis=1)
    error = np.abs(jog.ref_height.numpy() - actual).max()
    assert error < 2e-6, error
    steady = jog.labels == 2
    air_ref = ~jog.support.any(1)
    ref_min = jog.ref_height.amin(-1)
    air_med = float(ref_min[steady & air_ref].median()) * 1000
    assert 18.0 <= air_med <= 22.0, air_med

    flight = int((jog.forward & air_ref).nonzero()[0, 0])
    # Find the peak air frame for the 25 mm target clamp check.
    flight = int(
        torch.where(jog.forward & air_ref, ref_min, torch.full_like(ref_min, -1)).argmax()
    )
    single = int(((jog.labels == 2) & (jog.support.sum(1) == 1)).nonzero()[0, 0])
    stand = int((jog.labels == 0).nonzero()[0, 0])
    frames = torch.tensor([flight, single, stand])
    # Force reference target above clamp to verify 25 mm cap.
    jog.ref_height = jog.ref_height.clone()
    jog.ref_height[flight] = 0.05

    pos = torch.zeros(3, 3, 3, requires_grad=True)
    pos.data[:, :, 2] = -0.05
    rot = torch.eye(3).expand(3, 3, 3, 3).clone()
    rot[:, 0] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    vel = torch.zeros_like(pos)
    vel[:, 1:, 0] = 1.0
    ref_quat = torch.zeros(3, 3, 4)
    ref_quat[..., 0] = 1.0
    reference = (torch.zeros_like(pos), ref_quat, torch.zeros_like(vel), None)
    after = torch.zeros(3, 29)
    before = torch.cat([after, after], -1)
    jog.torso = jog.waist = jog.waist_roll = 0
    jog.ctx = SimpleNamespace(mean=torch.ones(1), scale=torch.ones(1))
    jog.legs = jog.kcol = jog.dcol = torch.tensor([0])
    jog.dyn = SimpleNamespace(proc=lambda x: x)
    jog.bounds = torch.tensor([[-2.0, 2.0]])
    jog.kp = torch.tensor([1.0])
    jog.kd = torch.tensor([1.0])
    jog.limit = torch.tensor([1.0])
    jog.stand = 1.0
    jog.load = 1.0
    ctx = torch.zeros(3, 1)
    executed = torch.zeros(3, 29)

    cost, stats = jog.penalty(frames, (pos, rot, vel, None), reference, before, after, executed, ctx)
    assert len(stats) == 11 and not stats.requires_grad
    names = ("contact", "flight", "landing", "drift")
    details = dict(zip(jog.gait_metric_names, stats[5:], strict=True))
    torch.testing.assert_close(
        stats[0], sum(details[k] for k in names), atol=1e-6, rtol=0
    )
    # Contact 含支撑防滑 0.05 + 单支撑摆动脚防粘地惩罚
    height = jog.clearance(pos[:, jog.feet, 2], rot[:, jog.feet, 2], after)
    sup_s = jog.support[single]
    sw_mask = ~sup_s
    ref_sw = (jog.ref_height[single] * sw_mask).sum().clamp(0.0, SWING_TARGET_MAX)
    sw_err = (ref_sw - (height[1] * sw_mask).sum()).relu()
    exp_swing = SWING_LIN * sw_err + SWING_QUAD * sw_err.square()
    torch.testing.assert_close(details["contact"], (0.05 + exp_swing) / 3.0, atol=1e-5, rtol=0)
    torch.testing.assert_close(cost[1], 0.05 + exp_swing, atol=1e-5, rtol=0)
    # Flight 使用 8× 强化后的 80/3200 混合项对接 25 mm 截断目标
    target = jog.ref_height[frames].amin(-1).clamp(0.0, 0.025)
    air = ~jog.support[frames].any(-1)
    err = (target - height.amin(-1)).relu()
    expected_flight = air * (FLIGHT_LIN * err + FLIGHT_QUAD * err.square())
    torch.testing.assert_close(cost[0], expected_flight[0], atol=1e-5, rtol=0)
    assert abs(float(target[0]) - 0.025) < 1e-7
    assert cost[2] == 0 and details["flight"] > 0
    cost.sum().backward()
    assert torch.isfinite(pos.grad).all()
    assert pos.grad[0, 1:, 2].sum() < 0

    # Drift includes 0.5 * yaw_err^2 on active frames.
    yaw = 0.1
    c, s = np.cos(yaw), np.sin(yaw)
    yaw_rot = torch.eye(3).expand(1, 3, 3, 3).clone()
    yaw_rot[:, 0] = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    ref_q = torch.zeros(1, 3, 4)
    ref_q[..., 0] = 1.0
    ref_one = (torch.zeros(1, 3, 3), ref_q, torch.zeros(1, 3, 3), None)
    pos1 = torch.zeros(1, 3, 3)
    vel1 = torch.zeros(1, 3, 3)
    _, det = jog.gait_penalty(
        torch.tensor([flight]), (pos1, yaw_rot, vel1, None), ref_one, after[:1], None, None
    )
    drift_index = jog.gait_metric_names.index("drift")
    torch.testing.assert_close(det[drift_index], torch.tensor(0.5 * yaw**2), atol=1e-6, rtol=0)
    print("PASS geometry/rewards FK err", error, "air_median_mm", round(air_med, 2))


def test_load_thresholds():
    p, _, _, motion = load_motion()
    m = Sole(DEFAULT_MODEL).model
    jog = make_penalty_obj(m, motion, p)
    stand = int((jog.labels == 0).nonzero()[0, 0])
    active = int(jog.forward.nonzero()[0, 0])
    frames = torch.tensor([stand, active, stand])
    jog.gate = jog.gate.clone()
    jog.gate[stand] = 1.0
    jog.gate[active] = 0.0
    jog.torso = jog.waist = jog.waist_roll = 0
    jog.ctx = SimpleNamespace(mean=torch.ones(1), scale=torch.ones(1))
    jog.legs = jog.kcol = jog.dcol = torch.tensor([0])
    jog.dyn = SimpleNamespace(proc=lambda x: x)
    jog.bounds = torch.tensor([[-2.0, 2.0]])
    jog.kp = torch.tensor([1.0])
    jog.kd = torch.tensor([1.0])
    jog.limit = torch.tensor([1.0])
    jog.stand = 1.0
    jog.load = 1.0
    pos = torch.zeros(3, 3, 3)
    rot = torch.eye(3).expand(3, 3, 3, 3).clone()
    rot[:, 0] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    vel = torch.zeros(3, 3, 3)
    ref_quat = torch.zeros(3, 3, 4)
    ref_quat[..., 0] = 1.0
    reference = (torch.zeros(3, 3, 3), ref_quat, torch.zeros_like(vel), None)
    after = torch.zeros(3, 29)
    before = torch.cat([after, after], -1)
    executed = torch.zeros(3, 29)
    # row0 standing: tau=0.75 -> excess .07; row1 active: tau=0.85 -> excess .05 * 0.7
    executed[0, 0] = 0.75
    executed[1, 0] = 0.85
    ctx = torch.zeros(3, 1)
    _, stats = jog.penalty(frames, (pos, rot, vel, None), reference, before, after, executed, ctx)
    def mix(x):
        return x + 4.0 * x * x
    expected = (12 * mix(0.75 - 0.68) + 0.7 * 12 * mix(0.85 - 0.80)) / 3
    torch.testing.assert_close(stats[2], torch.tensor(expected), atol=1e-5, rtol=0)
    print("PASS L thresholds stand=0.68/active=0.80*0.7")


def test_curriculum_lr_scratch():
    obj = Jog61.__new__(Jog61)
    obj.smoke = False
    obj.stage = -1
    obj.targets = torch.tensor(
        [[0.15, 0.15, 0.55, 0.15], [0.1, 0.1, 0.7, 0.1], [0.15, 0.2, 0.45, 0.2]]
    )
    obj.proportions = obj.targets[0].clone()
    obj.spec = SimpleNamespace(raw=torch.zeros(4, 3))
    checks = [
        (0, 0, 0.85, 0.85, 1.0, 0.01, 0.0),
        (24999, 0, 0.85, 0.85, 1.0, 0.01, 0.0),
        (25000, 1, 0.60, 0.58, 0.75, 0.04, 0.0),
        (54999, 1, 0.60, 0.58, 0.75, 0.04, 0.0),
        (55000, 2, 0.55, 0.58, 0.75, 0.04, 0.20),
        (79999, 2, 0.55, 0.58, 0.75, 0.04, 0.20),
    ]
    for step, stage, nom, leg_min, waist_min, ankle, combo in checks:
        obj.curriculum(step)
        assert obj.stage == stage
        assert abs(obj.nominal_prob - nom) < 1e-9
        assert abs(float(obj.leg_levels.min()) - leg_min) < 1e-6
        assert abs(float(obj.waist_levels.min()) - waist_min) < 1e-6
        assert abs(obj.ankle_limit - ankle) < 1e-9
        assert abs(obj.combo_prob - combo) < 1e-9
        torch.testing.assert_close(obj.proportions, obj.targets[stage])
    for step, expected in [(0, 3e-4), (24999, 3e-4), (25000, 1.5e-4), (49999, 1.5e-4), (50000, 6e-5), (69999, 6e-5), (70000, 2e-5), (80000, 2e-5)]:
        assert abs(actor_lr_for(step) - expected) < 1e-12
    assert abs(actor_lr_for(200, smoke=True) - 2e-5) < 1e-12
    assert LR_SCHEDULE[0][1] == 3e-4
    assert GROUPS == ("J61",)
    # Scratch-only configure contract.
    args = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f45_group="",
            f46_group="",
            f50_group="",
            f51_group="",
            f52_group="",
            f45_parent="",
            f46_parent="",
            f50_parent="",
            f51_parent="",
            f52_parent="",
            f60_parent="",
            f61_group="J61",
            f61_seed=17,
            wandb_run_path=None,
            sampling_mode="return",
            history_length=5,
            actor_obs="proprio",
            tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, {"mjlab.managers.event_manager": events}):
        configure(args)
        assert args.env.seed == 17
        assert "f61" in args.env.events
        assert args.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
        assert args.runner.tasks.velocity.run_mode is True
        args.runner.f45_group = "W0"
        try:
            configure(args)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
    # OutputSpec61 keeps 3 dims (104D total) with symmetric ankle range.
    spec = OutputSpec61()
    env = SimpleNamespace(num_envs=4, device="cpu")
    assert spec.dim == 3
    assert spec.bind(env) == [(0.58, 1.0), (-0.04, 0.04), (0.75, 1.0)]
    norm = SimpleNamespace(
        _mean=torch.ones(4), _var=torch.full((4,), 2.0), _std=torch.full((4,), 3.0)
    )
    freeze_velocity_normalizer(SimpleNamespace(goal_normalizers={"velocity": norm}))
    assert torch.equal(norm._mean, torch.zeros(4))
    assert torch.equal(norm._std, torch.ones(4))
    assert torch.equal(norm._var, torch.ones(4))
    print("PASS curriculum/LR/configure/freeze")


def test_reset_sampling_symmetry():
    obj = Jog61.__new__(Jog61)
    obj.smoke = False
    obj.stage = -1
    obj.targets = torch.tensor(
        [[0.15, 0.15, 0.55, 0.15], [0.1, 0.1, 0.7, 0.1], [0.15, 0.2, 0.45, 0.2]]
    )
    obj.proportions = obj.targets[0].clone()
    n = 4000
    obj.spec = SimpleNamespace(raw=torch.zeros(n, 3))
    obj.labels = torch.zeros(n, dtype=torch.long)
    obj.motion_cmd = SimpleNamespace(time_steps=torch.zeros(n, dtype=torch.long))
    obj.samples = torch.zeros(4)
    obj.ctrl = torch.arange(4)
    obj.waist_ctrl = 4
    obj.qadr = torch.tensor([0, 1])
    obj.qbase = torch.zeros(n, 2)
    obj.gain = torch.ones(n, 4)
    obj.bias = torch.ones(n, 4, 2)
    obj.force = torch.ones(n, 4, 2)
    obj.waist_gain = torch.ones(n)
    obj.waist_bias = torch.ones(n, 2)
    obj.waist_force = torch.ones(n, 2)
    obj.model = SimpleNamespace(
        actuator_gainprm=torch.ones(n, 6, 1),
        actuator_biasprm=torch.ones(n, 6, 3),
        actuator_forcerange=torch.ones(n, 6, 2),
        qpos0=torch.zeros(n, 2),
    )
    done = torch.ones(n, dtype=torch.bool)
    for step, limit in ((0, 0.01), (25000, 0.04), (55000, 0.04)):
        torch.manual_seed(17)
        obj.curriculum(step)
        obj.reset(done)
        raw = obj.spec.raw
        assert raw[:, 1].abs().max() <= limit + 1e-6
        assert (raw[:, 1] > 0).any() and (raw[:, 1] < 0).any()
        # Both ±limit extremes appear in the stress stages.
        if step > 0:
            assert (raw[:, 1] > 0.9 * limit).any() and (raw[:, 1] < -0.9 * limit).any()
        # 85/60/55% nominal + stress combination.
        nominal = (raw[:, 0] == 1.0) & (raw[:, 2] == 1.0) & (raw[:, 1] == 0.0)
        if step == 0:
            assert nominal.float().mean() >= 0.80
        else:
            assert nominal.float().mean() >= 0.50
        if step == 55000:
            combo = (raw[:, 0] == 0.58) & (raw[:, 2] == 0.75) & (raw[:, 1].abs() == 0.04)
            assert combo.float().mean() >= 0.15
    # Explore noise is finite and non-zero.
    torch.manual_seed(17)
    a = torch.zeros(8, 29)
    got = obj.explore(a)
    assert torch.isfinite(got).all() and got.abs().sum() > 0
    print("PASS reset sampling symmetric ankle and full-combo stress")


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_dataset_contract()
    test_reset_sampler()
    test_geometry_and_rewards()
    test_load_thresholds()
    test_curriculum_lr_scratch()
    test_reset_sampling_symmetry()
    print("ALL 6.1 CPU TESTS PASSED")
