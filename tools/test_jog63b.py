"""exp_sm_f1_6.3b（护机甜点腾空 + 低 busI2 + 双膝/双髋Roll同步压峰）全量 CPU 契约与接线防漏单测。"""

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
    from supermimic.f62b import (
        BUS_HEAT_WEIGHT_62B,
        FLIGHT_LIN_62B,
        LOAD_ACTIVE_THRESH_62B,
        configure as configure_62b,
    )
    from supermimic.f63b import (
        AIR_STICK_CLEARANCE_63B,
        AIR_STICK_LIN_63B,
        AIR_STICK_QUAD_63B,
        AIR_TARGET_MAX_63B,
        AIR_TARGET_MIN_63B,
        BUS_HEAT_WEIGHT_63B,
        FLIGHT_LIN_63B,
        FLIGHT_QUAD_63B,
        HIP_ROLL_LOAD_SCALE_63B,
        KNEE_PITCH_LOAD_SCALE_63B,
        LANDING_STIFF_63B,
        LOAD_ACTIVE_THRESH_63B,
        LOAD_ACTIVE_WEIGHT_63B,
        LOAD_STAND_THRESH_63B,
        Jog63b,
        build_leg_load_weights_63b,
        configure as configure_63b,
        labels_61b,
    )


@dataclass
class VelocityCfg:
    command_noise: tuple[float, float, float] = (0.5, 0.5, 0.5)
    run_mode: bool = False


@dataclass
class TasksCfg:
    velocity: VelocityCfg = field(default_factory=VelocityCfg)


def load_motion():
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


def test_wiring_completeness():
    # 防漏校验：确保 f46/sim_context/runner/train 全部完整接入 I63B / f63b
    f46_txt = (ROOT / "supermimic/src/supermimic/f46.py").read_text(encoding="utf-8")
    assert 'getattr(cfg, "f63b_group", "")' in f46_txt
    assert '"I63B"' in f46_txt and f46_txt.count('"I63B"') >= 3
    sc_txt = (ROOT / "supermimic/src/supermimic/sim_context.py").read_text(encoding="utf-8")
    assert '"f63b" in env.cfg.events' in sc_txt
    rn_txt = (ROOT / "supermimic/src/supermimic/runners/supermimic_runner.py").read_text(encoding="utf-8")
    assert "f63b_group" in rn_txt and "Jog63b" in rn_txt
    tr_txt = (ROOT / "supermimic/src/supermimic/scripts/train.py").read_text(encoding="utf-8")
    assert "f63b_group" in tr_txt
    print("PASS 6.3b wiring completeness (f46/sim_context/runner/train)")


def test_configure_and_mutex():
    a63b = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f63b_group="J63B", f63b_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_63b(a63b)
    assert a63b.runner.tasks.velocity.run_mode is False
    assert a63b.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    assert "f63b" in a63b.env.events and a63b.env.seed == 17

    bad = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f63b_group="J63B", f62b_group="J62B", f63b_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    for fn in (configure_63b, configure_62b):
        try:
            with patch.dict(sys.modules, MJ_PATCH):
                fn(bad)
            raise AssertionError("Expected ValueError on f63b + f62b")
        except ValueError:
            pass
    print("PASS 6.3b configure & mutex")


def test_jog63b_sweet_spot_and_knee_load():
    # 相对 6.2b 的精准回调方向核验
    assert 80.0 < FLIGHT_LIN_63B < FLIGHT_LIN_62B
    assert AIR_TARGET_MIN_63B == 0.013 and AIR_TARGET_MAX_63B == 0.017
    assert AIR_STICK_CLEARANCE_63B == 0.006 and AIR_STICK_LIN_63B > 0 and AIR_STICK_QUAD_63B > 0
    assert LOAD_STAND_THRESH_63B == 0.65 and LOAD_ACTIVE_THRESH_63B == 0.66
    assert LOAD_ACTIVE_THRESH_63B < LOAD_ACTIVE_THRESH_62B
    assert LOAD_ACTIVE_WEIGHT_63B >= 1.0
    assert BUS_HEAT_WEIGHT_63B > BUS_HEAT_WEIGHT_62B
    assert HIP_ROLL_LOAD_SCALE_63B >= 1.3 and KNEE_PITCH_LOAD_SCALE_63B >= 1.4
    assert LANDING_STIFF_63B > 0.06

    p, sole, motion = load_motion()
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    w_leg = build_leg_load_weights_63b(jnames, legs, HIP_ROLL_LOAD_SCALE_63B, KNEE_PITCH_LOAD_SCALE_63B)
    assert int((w_leg == HIP_ROLL_LOAD_SCALE_63B).sum()) == 2
    assert int((w_leg == KNEE_PITCH_LOAD_SCALE_63B).sum()) == 2
    assert int((w_leg == 1.0).sum()) == 4

    hook = object.__new__(Jog63b)
    hook.labels, _, hook.support, hook.gate, hook.cmd_vx = labels_61b(p, motion)
    hook.gate = hook.gate.float()
    hook.forward = hook.labels != 0
    hook.feet = torch.tensor([1, 2])
    hook.init_geometry(sole.model, motion)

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
    pos_stick[:, 2, 2] -= 0.045

    _, d_true = hook.gait_penalty(air_idx, (pos_true, rot_m, ref[2], ref[3]), ref, q, None, None)
    _, d_stick = hook.gait_penalty(air_idx, (pos_stick, rot_m, ref[2], ref[3]), ref, q, None, None)
    assert float(d_stick[1]) > float(d_true[1]) + 1.5
    print(f"PASS 6.3b flight+stick (true={float(d_true[1]):.3f} vs stick={float(d_stick[1]):.3f}) & hip_roll+knee_pitch weights")


def test_dry_run():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_63b.py"), "--full", "--dry-run"],
        text=True,
    )
    assert "--runner.f63b-group" in out and "J63B" in out and "Jog63b_scratch_s17_80000" in out
    assert "jog_forward_v0.3" in out
    print("PASS 6.3b launcher dry-run")


if __name__ == "__main__":
    test_wiring_completeness()
    test_configure_and_mutex()
    test_jog63b_sweet_spot_and_knee_load()
    test_dry_run()
    print("ALL 6.3b CPU TESTS PASSED")
