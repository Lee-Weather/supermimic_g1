"""exp_sm_f1_6.1b CPU 契约单测（数据集、32 组重采样、奖励与局部前向速度投影、归一化器冻结、课程与互斥）。"""

from dataclasses import dataclass, field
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

events = ModuleType("mjlab.managers.event_manager")
events.requires_model_fields = lambda *names: lambda fn: fn


class EventTermCfg:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


events.EventTermCfg = EventTermCfg
with patch.dict(sys.modules, {"mjlab.managers.event_manager": events}):
    from supermimic.f61b import (
        AIR_TARGET_MAX_61B,
        DRIFT_X_WEIGHT,
        DRIFT_Y_WEIGHT,
        DRIFT_YAW_WEIGHT,
        FLIGHT_LIN_61B,
        FLIGHT_QUAD_61B,
        GROUPS,
        LR_SCHEDULE,
        PROFILE_NAMES,
        PROFILE_WEIGHTS,
        STAGE_PHASE_RATIOS,
        SWING_LIN_61B,
        SWING_QUAD_61B,
        SWING_TARGET_MAX_61B,
        TRACK_VX_WEIGHT,
        Jog61b,
        OutputSpec61,
        actor_lr_for,
        balance,
        configure,
        freeze_velocity_normalizer_61b,
        labels_61b,
        reset_table_61b,
    )


@dataclass
class VelocityCfg:
    command_noise: tuple[float, float, float] = (0.5, 0.5, 0.5)
    run_mode: bool = True


@dataclass
class TasksCfg:
    velocity: VelocityCfg = field(default_factory=VelocityCfg)


def load_motion():
    """加载 jog_forward_v0.3/packed 并组装轻量 Motion 对象。"""
    p = ROOT / "datasets/jog_forward_v0.3/packed"

    def read_field(name):
        return torch.from_numpy(np.load(p / (name + ".npy")))

    fields = [
        read_field(k)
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
        motion_ends=read_field("motion_ends"),
        motion_names=names,
        body_state=lambda ix: fk(*(v[ix] for v in fields)),
    )
    return p, sole, fields, motion


def test_dataset_contract():
    p, _, fields, motion = load_motion()
    phase, profile, support, gate, vx = labels_61b(p, motion)
    assert len(motion.motion_names) == 432
    assert int(phase.shape[0]) == 368160
    # 标准 3 维速度接口：[vx, 0, 0]
    assert motion.jog_commands.shape == (368160, 3)
    assert not motion.jog_commands[:, 1:].any()
    assert not motion.jog_commands[phase == 0].any()
    assert float(vx[phase == 2].min()) >= 0.59
    assert float(vx[phase == 2].max()) <= 0.91
    assert set(profile.unique().tolist()) == set(range(len(PROFILE_NAMES)))
    # 部署限位检查：双踝 Pitch 严格在 [-0.45, +0.50] 内
    for side in ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
        k = motion.fk.joint_names.index(side)
        assert float(fields[2][:, k].min()) >= -0.45 + 1e-3
        assert float(fields[2][:, k].max()) <= 0.50 - 1e-3
    print(
        "PASS 6.1b dataset clips=432 frames=368160 cmd_dim=3",
        f"vx_steady=[{float(vx[phase==2].min()):.2f},{float(vx[phase==2].max()):.2f}]",
    )


def test_reset_sampler():
    p, _, _, motion = load_motion()
    phase, profile, _, _, _ = labels_61b(p, motion)
    bins = len(phase) // 10 + 1
    groups, targets, phases = reset_table_61b(phase, profile, bins, motion.motion_ends)
    assert groups.shape == (bins, 32)
    assert targets.shape == (3, 32)

    bounds = torch.arange(bins + 1) * (len(phase) - 2) // bins
    lo, hi = bounds[:-1], bounds[1:] - 1
    ends = motion.motion_ends.long()[None, :]
    unsafe = ((lo[:, None] < ends) & (hi[:, None] + 20 >= ends)).any(1)
    valid = groups.bool().any(1)
    assert not valid[unsafe].any()
    assert torch.equal(
        valid, ~unsafe & (phase[lo] == phase[hi]) & (profile[lo] == profile[hi])
    )

    exp_prof = torch.tensor(PROFILE_WEIGHTS)
    for t, expected_phase in zip(targets, STAGE_PHASE_RATIOS):
        probs = balance(torch.rand(len(groups)), groups, t)
        assert not probs[unsafe].any()
        total_phase = torch.zeros(4).scatter_add_(0, phases, probs)
        torch.testing.assert_close(total_phase, torch.tensor(expected_phase), atol=1e-5, rtol=0)
        torch.testing.assert_close(groups.T @ probs, t, atol=1e-5, rtol=0)
        prof_marg = (groups.T @ probs).view(8, 4).sum(1)
        torch.testing.assert_close(prof_marg, exp_prof, atol=1e-5, rtol=0)
    print(
        "PASS 6.1b reset sampler bins",
        bins,
        "valid",
        int(valid.sum()),
        "unsafe admitted",
        int(valid[unsafe].sum()),
    )


def make_penalty_obj(m, motion, p):
    jog = Jog61b.__new__(Jog61b)
    jog.feet = [1, 2]
    jog.labels, _, jog.support, jog.gate, jog.cmd_vx = labels_61b(p, motion)
    jog.gate = jog.gate.float()
    jog.forward = jog.labels != 0
    jog.init_geometry(m, motion)
    return jog


def test_geometry_rewards_and_vx_projection():
    p, sole, fields, motion = load_motion()
    m = sole.model
    jog = make_penalty_obj(m, motion, p)

    # 抽检 400 帧验证训练期 FK 足底净空与 MuJoCo 一致
    sample_idx = np.linspace(0, len(motion.root_pos_w) - 1, 400, dtype=int)
    q_sub = torch.cat([fields[0][sample_idx], fields[1][sample_idx], fields[2][sample_idx]], 1).numpy()
    actual = np.empty((len(sample_idx), 2))
    for i, x in enumerate(q_sub):
        sole.data.qpos[:] = x
        mj.mj_fwdPosition(m, sole.data)
        z = [
            np.min(v @ sole.data.geom_xmat[g].reshape(3, 3).T[:, 2] + sole.data.geom_xpos[g, 2])
            for g, v in sole.parts
        ]
        actual[i] = np.min(np.reshape(z, (2, 2)), axis=1)
    error = float(np.abs(jog.ref_height[sample_idx].numpy() - actual).max())
    assert error < 2e-6, error

    steady = jog.labels == 2
    air_ref = ~jog.support.any(1)
    ref_min = jog.ref_height.amin(-1)
    air_med = float(ref_min[steady & air_ref].median()) * 1000.0
    assert 15.5 <= air_med <= 18.5, air_med

    flight = int(
        torch.where(steady & air_ref, ref_min, torch.full_like(ref_min, -1)).argmax()
    )
    single = int((steady & (jog.support.sum(1) == 1)).nonzero()[0, 0])
    stand = int((jog.labels == 0).nonzero()[0, 0])
    frames = torch.tensor([flight, single, stand])

    # 强制抬高参考高度验证 20 mm 上限截断
    jog.ref_height = jog.ref_height.clone()
    jog.ref_height[flight] = 0.05

    # 验证带偏航旋转时骨盆局部前向速度 v_body_x 的精确投影 + 漂移/跟速公式
    yaw = 0.3
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    rot = torch.eye(3).expand(3, 3, 3, 3).clone()
    # 骨盆旋转 yaw（局部 X 轴在世界系为 [cos, sin, 0]）
    rot[0, 0] = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    # 第 2 帧（stand）对齐 F1 lumbar_pitch_link 无侧倾姿态（rot[2, torso, 2, 2] == 0）
    rot[2, 0] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    # 保持脚底向下法向，避免影响 clearance
    pos = torch.zeros(3, 3, 3, requires_grad=True)
    pos.data[:, :, 2] = -0.05
    pos.data[0, 0, 0] = 0.10  # dx = 0.10
    pos.data[0, 0, 1] = -0.08  # dy = -0.08
    vel = torch.zeros(3, 3, 3, requires_grad=True)
    # 沿骨盆局部 X 轴给速度 1.10 m/s（世界系 [1.1*cos, 1.1*sin, 0]）
    v_b_true = 1.10
    vel.data[0, 0, 0] = v_b_true * cy
    vel.data[0, 0, 1] = v_b_true * sy
    vel.data[1, 1:, 0] = 1.0  # 支撑脚滑移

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

    cost, stats = jog.penalty(
        frames,
        (pos, rot, vel, None),
        reference,
        before,
        after,
        torch.zeros(3, 29),
        torch.zeros(3, 1),
    )
    assert len(stats) == 11 and not stats.requires_grad
    details = dict(zip(jog.gait_metric_names, stats[5:], strict=True))
    # 校验第 0 帧的 drift = 0.15*dx^2 + 0.60*dy^2 + 0.80*yaw^2 + 0.35*(v_b_true - cmd_vx)^2
    cmd_v0 = float(jog.cmd_vx[flight])
    cmd_v1 = float(jog.cmd_vx[single])
    exp_drift0 = (
        DRIFT_X_WEIGHT * 0.10**2
        + DRIFT_Y_WEIGHT * (-0.08) ** 2
        + DRIFT_YAW_WEIGHT * yaw**2
        + TRACK_VX_WEIGHT * (v_b_true - cmd_v0) ** 2
    )
    exp_drift1 = TRACK_VX_WEIGHT * (0.0 - cmd_v1) ** 2
    torch.testing.assert_close(
        details["drift"], torch.tensor((exp_drift0 + exp_drift1) / 3.0), atol=1e-5, rtol=0
    )
    # 校验 flight 20 mm 上限（60/2400）与单支撑摆动脚防粘地惩罚
    height = jog.clearance(pos[:, jog.feet, 2], rot[:, jog.feet, 2], after)
    err0 = (torch.tensor(AIR_TARGET_MAX_61B) - height[0].amin()).relu()
    exp_flight0 = FLIGHT_LIN_61B * err0 + FLIGHT_QUAD_61B * err0.square()
    torch.testing.assert_close(details["flight"], exp_flight0 / 3.0, atol=1e-5, rtol=0)
    sw_mask = ~jog.support[single]
    ref_sw = (jog.ref_height[single] * sw_mask).sum().clamp(0.0, SWING_TARGET_MAX_61B)
    sw_err = (ref_sw - (height[1] * sw_mask).sum()).relu()
    exp_sw = SWING_LIN_61B * sw_err + SWING_QUAD_61B * sw_err.square()
    torch.testing.assert_close(details["contact"], (0.05 + exp_sw) / 3.0, atol=1e-5, rtol=0)
    assert cost[2] == 0
    cost.sum().backward()
    assert torch.isfinite(pos.grad).all() and torch.isfinite(vel.grad).all()
    assert pos.grad[0, 1:, 2].sum() < 0  # 鼓励双脚向上离地
    print("PASS 6.1b geometry/rewards/vx-proj FK err", f"{error:.2e}", "air_med_mm", round(air_med, 2))


def test_configure_lr_and_frozen_3d_normalizer():
    assert GROUPS == ("J61B",)
    assert actor_lr_for(0) == 3e-4
    assert actor_lr_for(25000) == 1.5e-4
    assert actor_lr_for(50000) == 6e-5
    assert actor_lr_for(70000) == 2e-5
    assert actor_lr_for(63, smoke=True) == 1.5e-4

    args = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f61b_group="J61B",
            f61b_seed=17,
            f61_group="",
            sampling_mode="return",
            history_length=5,
            actor_obs="proprio",
            tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, {"mjlab": ModuleType("mjlab"), "mjlab.managers": ModuleType("mjlab.managers"), "mjlab.managers.event_manager": events}):
        configure(args)
    assert args.env.seed == 17
    assert args.runner.tasks.velocity.run_mode is False
    assert args.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    assert "f61b" in args.env.events

    # 互斥：同时启 f61 与 f61b 应报错
    args_bad = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f61b_group="J61B",
            f61b_seed=17,
            f61_group="J61",
            sampling_mode="return",
            history_length=5,
            actor_obs="proprio",
            tasks=TasksCfg(),
        ),
    )
    try:
        with patch.dict(sys.modules, {"mjlab": ModuleType("mjlab"), "mjlab.managers": ModuleType("mjlab.managers"), "mjlab.managers.event_manager": events}):
            configure(args_bad)
        raise AssertionError("Expected mutual exclusion error")
    except ValueError:
        pass

    # 验证 3 维 velocity 归一化器被冻结（即使调用 update_normalization 也不会发生 vy=wz=0 方差坍缩）
    rsl_mod = ModuleType("rsl_rl.modules")
    rsl_mod.EmpiricalNormalization = torch.nn.Module
    td_mod = ModuleType("tensordict")
    td_mod.TensorDict = dict
    with patch.dict(
        sys.modules,
        {
            "rsl_rl": ModuleType("rsl_rl"),
            "rsl_rl.modules": rsl_mod,
            "tensordict": td_mod,
        },
    ):
        from supermimic.models import MultiEncoderAE

    class DummyNorm:
        def __init__(self, d):
            self._mean = torch.full((d,), 5.0)
            self._var = torch.full((d,), 9.0)
            self._std = torch.full((d,), 3.0)
            self.updated = False

        def update(self, x):
            self.updated = True

    actor = SimpleNamespace(
        obs_normalizer=DummyNorm(93),
        goal_normalizers={"motion": DummyNorm(10), "velocity": DummyNorm(3)},
        _task_names=("motion", "velocity"),
        slot_ranges=lambda n: ((0, n // 2), (n // 2, n)),
    )
    freeze_velocity_normalizer_61b(actor)
    assert getattr(actor, "_freeze_velocity_norm", False) is True
    torch.testing.assert_close(actor.goal_normalizers["velocity"]._mean, torch.zeros(3))
    torch.testing.assert_close(actor.goal_normalizers["velocity"]._std, torch.ones(3))

    obs_td = {
        "history": torch.zeros(8, 5, 93),
        "goal_motion": torch.ones(8, 10),
        "goal_velocity": torch.tensor([[0.8, 0.0, 0.0]] * 8),
    }
    MultiEncoderAE.update_normalization(actor, obs_td)
    assert actor.obs_normalizer.updated is True
    assert actor.goal_normalizers["motion"].updated is True
    assert actor.goal_normalizers["velocity"].updated is False
    print("PASS 6.1b configure/LR/3D-frozen-normalizer")


def test_output_spec_and_dry_run():
    spec = OutputSpec61()
    env = SimpleNamespace(num_envs=4, device="cpu")
    bounds = spec.bind(env)
    assert spec.dim == 3 and bounds == [(0.58, 1.0), (-0.04, 0.04), (0.75, 1.0)]
    import subprocess
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_61b.py"), "--dry-run"],
        text=True,
    )
    assert "--runner.f61b-group" in out and "J61B" in out and "jog_forward_v0.3" in out
    print("PASS 6.1b OutputSpec61 & train_f1_61b.py --dry-run")


if __name__ == "__main__":
    test_dataset_contract()
    test_reset_sampler()
    test_geometry_rewards_and_vx_projection()
    test_configure_lr_and_frozen_3d_normalizer()
    test_output_spec_and_dry_run()
    print("ALL 6.1b CPU TESTS PASSED")
