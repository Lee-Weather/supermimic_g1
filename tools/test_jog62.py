"""exp_sm_f1_6.2 与 6.2b 全量 CPU 契约单测（护机负载、hip_roll 专项权、母线热惩罚、锁漂、防擦地硬罚、±0.05 对称踝与互斥）。"""

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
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
MJ_PATCH = {
    "mjlab": ModuleType("mjlab"),
    "mjlab.managers": ModuleType("mjlab.managers"),
    "mjlab.managers.event_manager": events,
}
with patch.dict(sys.modules, MJ_PATCH):
    from supermimic.f62 import (
        AIR_TARGET_MAX_62,
        BUS_HEAT_WEIGHT_62,
        DRIFT_VXY_WEIGHT_62,
        DRIFT_XY_WEIGHT_62,
        DRIFT_YAW_WEIGHT_62,
        FLIGHT_LIN_62,
        FLIGHT_QUAD_62,
        HIP_ROLL_LOAD_SCALE_62,
        LANDING_STIFF_62,
        LANDING_VEL_THRESH_62,
        LOAD_ACTIVE_THRESH_62,
        STAGE_CFG_62,
        Jog62,
        OutputSpec62,
        build_leg_load_weights,
        configure as configure_62,
    )
    from supermimic.f62b import (
        AIR_STICK_CLEARANCE_62B,
        AIR_STICK_LIN_62B,
        AIR_STICK_QUAD_62B,
        AIR_TARGET_MAX_62B,
        AIR_TARGET_MIN_62B,
        BUS_HEAT_WEIGHT_62B,
        FLIGHT_LIN_62B,
        FLIGHT_QUAD_62B,
        HIP_ROLL_LOAD_SCALE_62B,
        LOAD_ACTIVE_THRESH_62B,
        Jog62b,
        configure as configure_62b,
    )
    from supermimic.jog60_data import labels
    from supermimic.f61b import labels_61b


@dataclass
class VelocityCfg:
    command_noise: tuple[float, float, float] = (0.5, 0.5, 0.5)
    run_mode: bool = False


@dataclass
class TasksCfg:
    velocity: VelocityCfg = field(default_factory=VelocityCfg)


def load_motion(rel_dir: str):
    p = ROOT / rel_dir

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
    rows = [0] + [m.body(side + "_ankle_roll_link").id - 1 for side in ("left", "right")]
    fk = ForwardKinematics(m, torch.arange(1, m.nbody), torch.arange(7, 36), torch.tensor(rows))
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
    return p, sole, motion


def test_output_spec62_and_configure():
    spec = OutputSpec62()
    bounds = spec.bind(SimpleNamespace(num_envs=4, device="cpu"))
    assert spec.name == "f62" and spec.dim == 3
    assert bounds == [(0.58, 1.0), (-0.055, 0.055), (0.75, 1.0)]
    assert STAGE_CFG_62[1]["ankle"] == 0.05 and STAGE_CFG_62[2]["ankle"] == 0.05

    a62 = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f62_group="J62", f62_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_62(a62)
    assert a62.runner.tasks.velocity.run_mode is True and "f62" in a62.env.events

    a62b = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f62b_group="J62B", f62b_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_62b(a62b)
    assert a62b.runner.tasks.velocity.run_mode is False and "f62b" in a62b.env.events
    print("PASS 6.2/6.2b OutputSpec62 (±0.055) & configure")


def test_jog62_rewards_and_hip_roll_bus_heat():
    p, sole, motion = load_motion("datasets/jog_inplace_v0.2/packed")
    m = sole.model
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    w_leg = build_leg_load_weights(jnames, legs, HIP_ROLL_LOAD_SCALE_62)
    assert int((w_leg == HIP_ROLL_LOAD_SCALE_62).sum()) == 2
    assert int((w_leg == 1.0).sum()) == 6

    jog = Jog62.__new__(Jog62)
    jog.feet = [1, 2]
    jog.labels, _, jog.support, jog.gate = labels(p, motion)
    jog.gate = jog.gate.float()
    jog.forward = jog.labels != 0
    jog.init_geometry(m, motion)
    jog.torso = jog.waist = jog.waist_roll = 0
    jog.legs = legs
    jog.leg_load_weights = w_leg
    jog.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.zeros(16))
    jog.kcol = torch.arange(8)
    jog.dcol = torch.arange(8, 16)
    jog.dyn = SimpleNamespace(proc=lambda x: x)
    jog.bounds = torch.full((8, 2), 2.0)
    jog.bounds[:, 0] = -2.0
    jog.kp = torch.full((8,), 100.0)
    jog.kd = torch.zeros(8)
    jog.limit = torch.full((8,), 130.0)
    jog.stand = 1.0
    jog.load = 1.0

    air_idx = int((jog.forward & (~jog.support.any(1))).nonzero()[0, 0])
    frames = torch.tensor([air_idx])
    pos = torch.zeros(1, 3, 3, requires_grad=True)
    pos.data[:, :, 2] = -0.05
    rot = torch.eye(3).expand(1, 3, 3, 3).clone()
    vel = torch.zeros(1, 3, 3)
    vel[0, 0, 0] = 0.15  # 水平慢漂速度
    vel[0, 0, 1] = -0.10
    vel[0, 1:, 2] = -0.60  # 落地冲击
    ref_q = torch.zeros(1, 3, 4)
    ref_q[..., 0] = 1.0
    ref = (torch.zeros(1, 3, 3), ref_q, torch.zeros(1, 3, 3), None)
    after = torch.zeros(1, 29)
    before = torch.zeros(1, 58)
    # 给左 hip_roll 施加 104 N·m（0.80×limit，超过 0.65×limit 触发 1.6× 专项加权 + 母线热惩罚）
    executed = torch.zeros(1, 29)
    l_hr = jnames.index("left_hip_roll_joint")
    executed[0, l_hr] = 1.04  # tau = 100 * 1.04 = 104 N·m

    cost, stats = jog.penalty(frames, (pos, rot, vel, None), ref, before, after, executed, torch.zeros(1, 16))
    details = dict(zip(jog.gait_metric_names, stats[5:], strict=True))
    # 校验活动期水平速度锁漂
    exp_drift = DRIFT_VXY_WEIGHT_62 * (0.15**2 + (-0.10) ** 2)
    torch.testing.assert_close(details["drift"], torch.tensor(exp_drift), atol=1e-5, rtol=0)
    # 校验落地缓冲（双脚均 height < 0.025, vz = -0.60, thresh = 0.35）
    exp_land = LANDING_STIFF_62 * 2.0 * (0.60 - LANDING_VEL_THRESH_62) ** 2
    torch.testing.assert_close(details["landing"], torch.tensor(exp_land), atol=1e-5, rtol=0)
    # 校验 16 mm 腾空上限 + 50/2000 权
    h = jog.clearance(pos[:, jog.feet, 2], rot[:, jog.feet, 2], after)
    err = (torch.tensor(AIR_TARGET_MAX_62) - h.amin(-1)).relu()
    torch.testing.assert_close(details["flight"], (FLIGHT_LIN_62 * err + FLIGHT_QUAD_62 * err.square()).mean(), atol=1e-5, rtol=0)
    # 校验 hip_roll 1.6× + 0.65× 起罚 + 母线热项
    rel = 104.0 / 130.0
    ex = rel - LOAD_ACTIVE_THRESH_62
    mix_hr = (ex + 4.0 * ex**2) * HIP_ROLL_LOAD_SCALE_62
    exp_load = (8.0 * mix_hr + 4.0 * (mix_hr / 8.0)) + BUS_HEAT_WEIGHT_62 * (rel**2 / 8.0)
    torch.testing.assert_close(stats[2], torch.tensor(exp_load), atol=1e-4, rtol=0)
    cost.sum().backward()
    assert torch.isfinite(pos.grad).all() and pos.grad[0, 1:, 2].sum() < 0
    print("PASS 6.2 rewards (vel_xy lock, 16mm flight, 0.65x L + 1.6x hip_roll + bus_heat)")


def test_jog62b_air_stick_and_load():
    p, sole, motion = load_motion("datasets/jog_forward_v0.3/packed")
    m = sole.model
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    jog = Jog62b.__new__(Jog62b)
    jog.feet = [1, 2]
    jog.labels, _, jog.support, jog.gate, jog.cmd_vx = labels_61b(p, motion)
    jog.gate = jog.gate.float()
    jog.forward = jog.labels != 0
    jog.init_geometry(m, motion)
    jog.torso = jog.waist = jog.waist_roll = 0
    jog.legs = legs
    jog.leg_load_weights = build_leg_load_weights(jnames, legs, HIP_ROLL_LOAD_SCALE_62B)
    jog.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.zeros(16))
    jog.kcol = torch.arange(8)
    jog.dcol = torch.arange(8, 16)
    jog.dyn = SimpleNamespace(proc=lambda x: x)
    jog.bounds = torch.full((8, 2), 2.0)
    jog.bounds[:, 0] = -2.0
    jog.kp = torch.full((8,), 100.0)
    jog.kd = torch.zeros(8)
    jog.limit = torch.full((8,), 130.0)
    jog.stand = 1.0
    jog.load = 1.0

    air_idx = int(((jog.labels == 2) & (~jog.support.any(1))).nonzero()[0, 0])
    frames = torch.tensor([air_idx])
    pos = torch.zeros(1, 3, 3, requires_grad=True)
    # 模拟“一脚抬高 40 mm，另一脚擦地 2 mm”的伪腾空，验证防擦地硬罚生效！
    # clearance = pos_z + min_offset (~-0.034)，此处设 pos_z 使两脚贴地（height < 0）触发全额 stick_err
    pos.data[:, :, 2] = 0.0
    rot = torch.eye(3).expand(1, 3, 3, 3).clone()
    vel = torch.zeros(1, 3, 3)
    ref_q = torch.zeros(1, 3, 4)
    ref_q[..., 0] = 1.0
    ref = (torch.zeros(1, 3, 3), ref_q, torch.zeros(1, 3, 3), None)
    after = torch.zeros(1, 29)
    before = torch.zeros(1, 58)
    executed = torch.zeros(1, 29)
    executed[0, jnames.index("right_hip_roll_joint")] = 1.04  # 104 N·m = 0.80×limit > 0.70×limit

    cost, stats = jog.penalty(frames, (pos, rot, vel, None), ref, before, after, executed, torch.zeros(1, 16))
    details = dict(zip(jog.gait_metric_names, stats[5:], strict=True))
    h = jog.clearance(pos[:, jog.feet, 2], rot[:, jog.feet, 2], after)
    tgt = jog.ref_height[frames].amin(-1).clamp(AIR_TARGET_MIN_62B, AIR_TARGET_MAX_62B)
    assert AIR_TARGET_MIN_62B - 1e-6 <= float(tgt[0]) <= AIR_TARGET_MAX_62B + 1e-6
    aerr = (tgt - h.amin(-1)).relu()
    serr = (AIR_STICK_CLEARANCE_62B - h).relu()
    exp_f = FLIGHT_LIN_62B * aerr + FLIGHT_QUAD_62B * aerr.square() + (AIR_STICK_LIN_62B * serr + AIR_STICK_QUAD_62B * serr.square()).sum(-1)
    torch.testing.assert_close(details["flight"], exp_f.mean(), atol=1e-4, rtol=0)
    # 校验 0.70× 起罚 + 1.3× hip_roll + bus_heat
    rel = 104.0 / 130.0
    ex = rel - LOAD_ACTIVE_THRESH_62B
    mix_hr = (ex + 4.0 * ex**2) * HIP_ROLL_LOAD_SCALE_62B
    exp_load = (8.0 * mix_hr + 4.0 * (mix_hr / 8.0)) + BUS_HEAT_WEIGHT_62B * (rel**2 / 8.0)
    torch.testing.assert_close(stats[2], torch.tensor(exp_load), atol=1e-4, rtol=0)
    cost.sum().backward()
    assert torch.isfinite(pos.grad).all() and pos.grad[0, 1:, 2].sum() < 0
    print("PASS 6.2b rewards (18-22mm floor, 140/5600 flight + air_stick, 0.70x L + 1.3x hip_roll)")


def test_dry_runs():
    o1 = subprocess.check_output([sys.executable, str(ROOT / "tools/train_f1_62.py"), "--dry-run"], text=True)
    o2 = subprocess.check_output([sys.executable, str(ROOT / "tools/train_f1_62b.py"), "--dry-run"], text=True)
    assert "J62" in o1 and "jog_inplace_v0.2" in o1
    assert "J62B" in o2 and "jog_forward_v0.3" in o2
    print("PASS 6.2/6.2b launcher dry-runs")


if __name__ == "__main__":
    test_output_spec62_and_configure()
    test_jog62_rewards_and_hip_roll_bus_heat()
    test_jog62b_air_stick_and_load()
    test_dry_runs()
    print("ALL 6.2 & 6.2b CPU TESTS PASSED")
