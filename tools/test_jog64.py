"""exp_sm_f1_6.4（低腾空 3 帧数据集 jog_inplace_v0.3 + 防单脚定身 + 双髋Roll/双膝同步压峰）全量 CPU 契约与防漏单测。"""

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
    from supermimic.f63 import (
        BUS_HEAT_WEIGHT_63,
        DRIFT_VXY_WEIGHT_63,
        FLIGHT_LIN_63,
        configure as configure_63,
    )
    from supermimic.f63b import build_leg_load_weights_63b
    from supermimic.f64 import (
        AIR_STICK_CLEARANCE_64,
        AIR_STICK_LIN_64,
        AIR_TARGET_MAX_64,
        AIR_TARGET_MIN_64,
        BUS_HEAT_WEIGHT_64,
        DRIFT_VXY_WEIGHT_64,
        FLIGHT_LIN_64,
        HIP_ROLL_LOAD_SCALE_64,
        KNEE_PITCH_LOAD_SCALE_64,
        LOAD_ACTIVE_THRESH_64,
        SWING_TARGET_MAX_64,
        Jog64,
        configure as configure_64,
        reset_table_61,
    )
    from supermimic.jog60_data import labels


@dataclass
class VelocityCfg:
    command_noise: tuple[float, float, float] = (0.5, 0.5, 0.5)
    run_mode: bool = False


@dataclass
class TasksCfg:
    velocity: VelocityCfg = field(default_factory=VelocityCfg)


def load_v03_motion():
    p = ROOT / "datasets/jog_inplace_v0.3/packed"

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
    f46_txt = (ROOT / "supermimic/src/supermimic/f46.py").read_text(encoding="utf-8")
    assert 'getattr(cfg, "f64_group", "")' in f46_txt
    assert f46_txt.count('"I64"') >= 3
    sc_txt = (ROOT / "supermimic/src/supermimic/sim_context.py").read_text(encoding="utf-8")
    assert '"f64" in env.cfg.events' in sc_txt
    rn_txt = (ROOT / "supermimic/src/supermimic/runners/supermimic_runner.py").read_text(encoding="utf-8")
    assert "f64_group" in rn_txt and "Jog64" in rn_txt
    tr_txt = (ROOT / "supermimic/src/supermimic/scripts/train.py").read_text(encoding="utf-8")
    assert "f64_group" in tr_txt
    print("PASS 6.4 wiring completeness (f46/sim_context/runner/train)")


def test_configure_and_mutex():
    a64 = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f64_group="J64", f64_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_64(a64)
    assert a64.runner.tasks.velocity.run_mode is True
    assert a64.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    assert "f64" in a64.env.events and a64.env.seed == 17

    bad = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={}),
        runner=SimpleNamespace(
            f64_group="J64", f63_group="J63", f64_seed=17, sampling_mode="return",
            history_length=5, actor_obs="proprio", tasks=TasksCfg(),
        ),
    )
    for fn in (configure_64, configure_63):
        try:
            with patch.dict(sys.modules, MJ_PATCH):
                fn(bad)
            raise AssertionError("Expected ValueError on f64 + f63")
        except ValueError:
            pass
    print("PASS 6.4 configure & mutex")


def test_v03_dataset_and_jog64_rewards():
    # 相对 6.3 的精准修正方向核验
    assert 60.0 < FLIGHT_LIN_64 < FLIGHT_LIN_63
    assert AIR_TARGET_MIN_64 == 0.010 and AIR_TARGET_MAX_64 == 0.0135
    assert AIR_STICK_CLEARANCE_64 == 0.005 and AIR_STICK_LIN_64 == 25.0
    assert SWING_TARGET_MAX_64 == 0.040
    assert DRIFT_VXY_WEIGHT_64 < DRIFT_VXY_WEIGHT_63 * 0.5
    assert LOAD_ACTIVE_THRESH_64 == 0.65
    assert BUS_HEAT_WEIGHT_64 > BUS_HEAT_WEIGHT_63
    assert HIP_ROLL_LOAD_SCALE_64 >= 1.5 and KNEE_PITCH_LOAD_SCALE_64 >= 1.35

    p, sole, motion = load_v03_motion()
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    w_leg = build_leg_load_weights_63b(jnames, legs, HIP_ROLL_LOAD_SCALE_64, KNEE_PITCH_LOAD_SCALE_64)
    assert int((w_leg == HIP_ROLL_LOAD_SCALE_64).sum()) == 2
    assert int((w_leg == KNEE_PITCH_LOAD_SCALE_64).sum()) == 2

    hook = object.__new__(Jog64)
    hook.labels, source, hook.support, hook.gate = labels(p, motion)
    hook.gate = hook.gate.float()
    hook.forward = hook.labels != 0
    # 确认 v0.3 兼容 reset_table_61 且稳态腾空率落在 14%–16%
    steady_air = float((~hook.support.any(-1))[hook.labels == 2].float().mean())
    assert 0.14 <= steady_air <= 0.165, f"Unexpected v0.3 steady_air={steady_air:.4f}"
    bins = int(len(hook.labels) // 25)
    groups, targets, _ = reset_table_61(hook.labels, source, hook.support, bins, motion.motion_ends)
    assert groups.shape == (bins, 40) and targets.shape == (3, 40)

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
    pos_true[:, 1, 2] += 0.015
    pos_true[:, 2, 2] += 0.015
    pos_stick = pos_true.clone()
    pos_stick[:, 2, 2] -= 0.030

    _, d_true = hook.gait_penalty(air_idx, (pos_true, rot_m, ref[2], ref[3]), ref, q, None, None)
    _, d_stick = hook.gait_penalty(air_idx, (pos_stick, rot_m, ref[2], ref[3]), ref, q, None, None)
    assert float(d_stick[1]) > float(d_true[1]) + 1.0
    print(f"PASS 6.4 v0.3 dataset (steady_air={steady_air*100:.2f}%) & flight+stick (true={float(d_true[1]):.3f} vs stick={float(d_stick[1]):.3f})")


def test_dry_run():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_64.py"), "--full", "--dry-run"],
        text=True,
    )
    assert "--runner.f64-group" in out and "J64" in out and "Jog64_scratch_s17_80000" in out
    assert "jog_inplace_v0.3" in out
    print("PASS 6.4 launcher dry-run")


if __name__ == "__main__":
    test_wiring_completeness()
    test_configure_and_mutex()
    test_v03_dataset_and_jog64_rewards()
    test_dry_run()
    print("ALL 6.4 CPU TESTS PASSED")
