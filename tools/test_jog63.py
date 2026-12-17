"""exp_sm_f1_6.3 原地真实腾空 + 低载护机 + 锁漂全量 CPU 契约单测。"""

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import mujoco as mj  # noqa: F401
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
        BUS_HEAT_WEIGHT_62,
        FLIGHT_LIN_62,
        LOAD_ACTIVE_THRESH_62,
        OutputSpec62,
        STAGE_CFG_62,
        build_leg_load_weights,
        configure as configure_62,
    )
    from supermimic.f63 import (
        AIR_STICK_CLEARANCE_63,
        AIR_STICK_LIN_63,
        AIR_STICK_QUAD_63,
        AIR_TARGET_MAX_63,
        AIR_TARGET_MIN_63,
        BUS_HEAT_WEIGHT_63,
        DRIFT_VXY_WEIGHT_63,
        DRIFT_XY_WEIGHT_63,
        DRIFT_YAW_WEIGHT_63,
        FLIGHT_LIN_63,
        FLIGHT_QUAD_63,
        HIP_ROLL_LOAD_SCALE_63,
        LANDING_STIFF_63,
        LOAD_ACTIVE_THRESH_63,
        LOAD_STAND_THRESH_63,
        Jog63,
        configure as configure_63,
    )
    from supermimic.jog60_data import labels


@dataclass
class VelocityCfg:
    command_noise: tuple[float, float, float] = (0.5, 0.5, 0.5)
    run_mode: bool = False


@dataclass
class TasksCfg:
    velocity: VelocityCfg = field(default_factory=VelocityCfg)


def load_motion():
    p = ROOT / "datasets/jog_inplace_v0.2/packed"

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


def test_configure_and_mutex():
    a63 = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f63_group="J63", f63_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_63(a63)
    assert a63.runner.tasks.velocity.run_mode is True
    assert a63.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    assert "f63" in a63.env.events and a63.env.seed == 17

    # 互斥校验：6.3 不可与 6.2 混用
    bad = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f63_group="J63", f62_group="J62", f63_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    try:
        with patch.dict(sys.modules, MJ_PATCH):
            configure_63(bad)
        raise AssertionError("Expected ValueError on f63 + f62")
    except ValueError:
        pass
    try:
        with patch.dict(sys.modules, MJ_PATCH):
            configure_62(bad)
        raise AssertionError("Expected ValueError on f62 + f63")
    except ValueError:
        pass
    print("PASS 6.3 configure & mutex")


def test_jog63_flight_stick_load_drift():
    # 关键参数相对 6.2 的物理方向校验
    assert FLIGHT_LIN_63 > FLIGHT_LIN_62 * 2.0
    assert AIR_TARGET_MIN_63 == 0.014 and AIR_TARGET_MAX_63 == 0.018
    assert AIR_STICK_CLEARANCE_63 == 0.007 and AIR_STICK_LIN_63 > 0 and AIR_STICK_QUAD_63 > 0
    assert LOAD_STAND_THRESH_63 == 0.65 and LOAD_ACTIVE_THRESH_63 == 0.68
    assert LOAD_ACTIVE_THRESH_63 > LOAD_ACTIVE_THRESH_62
    assert BUS_HEAT_WEIGHT_63 < BUS_HEAT_WEIGHT_62
    assert HIP_ROLL_LOAD_SCALE_63 > 1.3
    assert DRIFT_XY_WEIGHT_63 > 2.5 and DRIFT_VXY_WEIGHT_63 > 3.0
    assert LANDING_STIFF_63 > 0.0

    p, sole, motion = load_motion()
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    w_leg = build_leg_load_weights(jnames, legs, HIP_ROLL_LOAD_SCALE_63)
    assert int((w_leg == HIP_ROLL_LOAD_SCALE_63).sum()) == 2

    hook = object.__new__(Jog63)
    hook.labels, _, hook.support, hook.gate = labels(p, motion)
    hook.gate = hook.gate.float()
    hook.forward = hook.labels != 0
    hook.feet = torch.tensor([1, 2])
    hook.init_geometry(sole.model, motion)

    # 找 16 帧参考腾空帧验证：单脚贴地 0 mm（伪腾空）必须远高于双脚离地 16 mm（真腾空）
    air_idx = torch.nonzero(hook.forward & (~hook.support.any(-1)), as_tuple=False).squeeze(-1)[:16]
    assert len(air_idx) == 16
    ref = motion.body_state(air_idx)
    q = motion.joint_pos[air_idx]
    w, x, y, z = ref[1].unbind(-1)
    rot_m = torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )
    pos_true = ref[0].clone()
    pos_true[:, 1, 2] += 0.025
    pos_true[:, 2, 2] += 0.025
    pos_stick = pos_true.clone()
    # 模拟 6.2 的伪腾空：左脚抬高 45 mm，右脚贴地 0 mm
    pos_stick[:, 1, 2] += 0.030
    pos_stick[:, 2, 2] -= 0.045

    g_true, d_true = hook.gait_penalty(air_idx, (pos_true, rot_m, ref[2], ref[3]), ref, q, None, None)
    g_stick, d_stick = hook.gait_penalty(air_idx, (pos_stick, rot_m, ref[2], ref[3]), ref, q, None, None)
    # flight 项为 d[1]
    assert float(d_stick[1]) > float(d_true[1]) + 2.0, f"stick={float(d_stick[1])}, true={float(d_true[1])}"

    # 验证水平速度锁漂梯度：v_xy = 0.15 m/s 必须明显高于 v_xy = 0
    vel0 = ref[2].clone()
    vel0[:, 0, :2] = 0.0
    vel_drift = vel0.clone()
    vel_drift[:, 0, 0] = 0.15
    _, d_v0 = hook.gait_penalty(air_idx, (pos_true, rot_m, vel0, ref[3]), ref, q, None, None)
    _, d_vd = hook.gait_penalty(air_idx, (pos_true, rot_m, vel_drift, ref[3]), ref, q, None, None)
    assert float(d_vd[3]) - float(d_v0[3]) > 0.08
    print(f"PASS 6.3 flight+stick (true={float(d_true[1]):.3f} vs stick={float(d_stick[1]):.3f}) & drift")


def test_dry_run():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_63.py"), "--full", "--dry-run"],
        text=True,
    )
    assert "--runner.f63-group" in out and "J63" in out and "Jog63_scratch_s17_80000" in out
    assert "jog_inplace_v0.2" in out
    spec = OutputSpec62()
    assert spec.bind(SimpleNamespace(num_envs=2, device="cpu")) == [(0.58, 1.0), (-0.055, 0.055), (0.75, 1.0)]
    assert STAGE_CFG_62[2]["ankle"] == 0.05
    print("PASS 6.3 launcher dry-run & OutputSpec62")


if __name__ == "__main__":
    test_configure_and_mutex()
    test_jog63_flight_stick_load_drift()
    test_dry_run()
    print("ALL 6.3 CPU TESTS PASSED")
