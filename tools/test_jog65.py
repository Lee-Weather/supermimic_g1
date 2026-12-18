"""exp_sm_f1_6.5（腾空硬指标原地小跑）全量 CPU 契约与接线防漏单测。"""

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
        self.params = kwargs.get("params", {})


events.EventTermCfg = EventTermCfg
MJ_PATCH = {
    "mjlab": ModuleType("mjlab"),
    "mjlab.managers": ModuleType("mjlab.managers"),
    "mjlab.managers.event_manager": events,
}
with patch.dict(sys.modules, MJ_PATCH):
    from supermimic.f63 import DRIFT_VXY_WEIGHT_63, FLIGHT_LIN_63, SWING_TARGET_MAX_63
    from supermimic.f64 import BUS_HEAT_WEIGHT_64, FLIGHT_LIN_64, configure as configure_64
    from supermimic.f64b import configure as configure_64b
    from supermimic.f65 import (
        AIR_STICK_CLEARANCE_65,
        AIR_STICK_LIN_65,
        AIR_STICK_QUAD_65,
        AIR_TARGET_MAX_65,
        AIR_TARGET_MIN_65,
        ANKLE_PITCH_Q_BOX_65,
        ANKLE_PITCH_TGT_BOX_65,
        BUS_HEAT_WEIGHT_65,
        DRIFT_VXY_WEIGHT_65,
        DRIFT_YAW_WEIGHT_65,
        FLIGHT_LIN_65,
        FLIGHT_QUAD_65,
        HIP_ROLL_LOAD_SCALE_65,
        KNEE_PITCH_LOAD_SCALE_65,
        SWING_TARGET_MAX_65,
        Jog65,
        build_leg_load_weights_63b,
        compute_soft_guard_65,
        configure as configure_65,
    )
    from supermimic.jog60_data import labels as labels_inplace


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


def test_wiring_completeness():
    """防漏校验：确保 f46/sim_context/runner/train 全部完整接入 I65 / f65。"""
    f46_txt = (ROOT / "supermimic/src/supermimic/f46.py").read_text(encoding="utf-8")
    assert 'getattr(cfg, "f65_group", "")' in f46_txt
    assert '"I65"' in f46_txt and f46_txt.count('"I65"') >= 3
    sc_txt = (ROOT / "supermimic/src/supermimic/sim_context.py").read_text(encoding="utf-8")
    assert '"f65" in env.cfg.events' in sc_txt
    rn_txt = (ROOT / "supermimic/src/supermimic/runners/supermimic_runner.py").read_text(encoding="utf-8")
    assert "f65_group" in rn_txt and "f65_seed" in rn_txt and "Jog65" in rn_txt
    tr_txt = (ROOT / "supermimic/src/supermimic/scripts/train.py").read_text(encoding="utf-8")
    assert "f65_group" in tr_txt
    print("PASS 6.5 wiring completeness (f46/sim_context/runner/train)")


def test_configure_and_mutex():
    """校验 6.5 为 469D (run_mode=True)、保留默认摩擦不扼杀原地起跳，且严格互斥。"""
    foot_ev = SimpleNamespace(params={"ranges": (0.3, 1.2)})
    a65 = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={"foot_friction": foot_ev}),
        runner=SimpleNamespace(
            f65_group="J65",
            f65_seed=17,
            sampling_mode="return",
            history_length=5,
            actor_obs="proprio",
            tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_65(a65)
    assert a65.runner.tasks.velocity.run_mode is True
    assert a65.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    assert a65.env.events["foot_friction"].params["ranges"] == (0.3, 1.2)
    assert "f65" in a65.env.events and a65.env.seed == 17

    bad_pairs = [
        (configure_65, dict(f65_group="J65", f64_group="J64", f65_seed=17)),
        (configure_64, dict(f65_group="J65", f64_group="J64", f64_seed=17)),
        (configure_65, dict(f65_group="J65", f64b_group="J64B", f65_seed=17)),
        (configure_64b, dict(f65_group="J65", f64b_group="J64B", f64b_seed=17)),
    ]
    for fn, kw in bad_pairs:
        bad = SimpleNamespace(
            env=SimpleNamespace(seed=0, events={}),
            runner=SimpleNamespace(
                sampling_mode="return",
                history_length=5,
                actor_obs="proprio",
                tasks=TasksCfg(),
                **kw,
            ),
        )
        try:
            with patch.dict(sys.modules, MJ_PATCH):
                fn(bad)
            raise AssertionError(f"Expected ValueError on {kw}")
        except ValueError:
            pass
    print("PASS 6.5 configure (469D run_mode=True, default friction) & mutex")


def test_jog65_flight_hard_metric_and_penalty():
    """校验 6.5 腾空驱动强于 6.3/6.4、vxy 显著低于 6.3、宽盒软护栏不压制正常蹬地且 13 维可微。"""
    assert FLIGHT_LIN_65 > FLIGHT_LIN_63 > FLIGHT_LIN_64
    assert AIR_TARGET_MIN_65 == 0.015 and AIR_TARGET_MAX_65 == 0.020
    assert AIR_STICK_CLEARANCE_65 == 0.008 and AIR_STICK_LIN_65 >= 50.0 and AIR_STICK_QUAD_65 >= 2400.0
    assert DRIFT_VXY_WEIGHT_65 < 1.5 < DRIFT_VXY_WEIGHT_63
    assert DRIFT_YAW_WEIGHT_65 >= 3.5
    assert BUS_HEAT_WEIGHT_65 < BUS_HEAT_WEIGHT_64
    assert 0.040 < SWING_TARGET_MAX_65 < SWING_TARGET_MAX_63

    # 校验宽盒软护栏在正常蹬地角（例如 ankle_pitch = +0.44）严格为 0
    ap_idx = torch.tensor([4, 10])
    ar_idx = torch.tensor([5, 11])
    tgt = torch.zeros(2, 29)
    q = torch.zeros(2, 29)
    tgt[0, ap_idx] = torch.tensor([ANKLE_PITCH_TGT_BOX_65[0], ANKLE_PITCH_TGT_BOX_65[1]])
    q[0, ap_idx] = torch.tensor([ANKLE_PITCH_Q_BOX_65[0], ANKLE_PITCH_Q_BOX_65[1]])
    tgt[1, ap_idx[0]] = ANKLE_PITCH_TGT_BOX_65[1] + 0.15
    sa, sw = compute_soft_guard_65(tgt, q, ap_idx, ar_idx, 13, 12)
    assert float(sa[0]) == 0.0 and float(sw[0]) == 0.0
    assert 0.03 < float(sa[1]) < 0.08

    # 校验 v0.2 数据集 + 真实腾空 vs 擦地惩罚差 + 端到端 13 维 penalty 可微
    p, sole, motion = load_motion()
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    hook = object.__new__(Jog65)
    hook.labels, _, hook.support, hook.gate = labels_inplace(p, motion)
    hook.gate = hook.gate.float()
    hook.forward = hook.labels != 0
    hook.feet = torch.tensor([1, 2])
    hook.torso = 0
    hook.stand = 1.0
    hook.load = 1.0
    hook.waist = jnames.index("lumbar_pitch_joint")
    hook.waist_roll = jnames.index("lumbar_roll_joint")
    hook.legs = legs
    hook.leg_load_weights = build_leg_load_weights_63b(
        jnames, legs, HIP_ROLL_LOAD_SCALE_65, KNEE_PITCH_LOAD_SCALE_65
    )
    hook.ankle_pitch_idx = torch.tensor([i for i, n in enumerate(jnames) if n.endswith("_ankle_pitch_joint")])
    hook.ankle_roll_idx = torch.tensor([i for i, n in enumerate(jnames) if n.endswith("_ankle_roll_joint")])
    hook.init_geometry(sole.model, motion)
    hook.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.zeros(16))
    hook.kcol = torch.arange(8)
    hook.dcol = torch.arange(8, 16)
    hook.kp = torch.full((8,), 100.0)
    hook.kd = torch.full((8,), 5.0)
    hook.limit = torch.full((8,), 130.0)
    hook.bounds = torch.stack([torch.full((8,), -2.0), torch.full((8,), 2.0)], dim=-1)
    hook.dyn = SimpleNamespace(proc=lambda x: x)

    air_idx = torch.nonzero(hook.forward & (~hook.support.any(-1)), as_tuple=False).squeeze(-1)[:16]
    assert len(air_idx) == 16
    ref = motion.body_state(air_idx)
    q_ref = motion.joint_pos[air_idx]
    dq_ref = motion.joint_vel[air_idx]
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
    _, d_true = hook.gait_penalty(air_idx, (pos_true, rot_m, ref[2], ref[3]), ref, q_ref, None, None)
    _, d_stick = hook.gait_penalty(air_idx, (pos_stick, rot_m, ref[2], ref[3]), ref, q_ref, None, None)
    assert float(d_stick[1]) > float(d_true[1]) + 2.5

    before = torch.cat([q_ref, dq_ref], dim=-1)
    after = torch.cat([q_ref, dq_ref], dim=-1)
    executed = q_ref.clone().detach().requires_grad_(True)
    ctx = torch.zeros(len(air_idx), 16)
    total, stats = hook.penalty(air_idx, (pos_stick, rot_m, ref[2], ref[3]), ref, before, after, executed, ctx)
    assert len(stats) == 5 + len(Jog65.gait_metric_names) == 13
    assert torch.isfinite(total).all() and torch.isfinite(stats).all()
    total.mean().backward()
    assert torch.isfinite(executed.grad).all()
    print(
        f"PASS 6.5 flight+stick (true={float(d_true[1]):.3f} vs stick={float(d_stick[1]):.3f}) "
        f"& 13-metric grad + wide guard"
    )


def test_dry_run():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_65.py"), "--full", "--dry-run"],
        text=True,
    )
    assert "--runner.f65-group" in out and "J65" in out and "Jog65_scratch_s17_80000" in out
    assert "jog_inplace_v0.2" in out
    print("PASS 6.5 launcher dry-run")


if __name__ == "__main__":
    test_wiring_completeness()
    test_configure_and_mutex()
    test_jog65_flight_hard_metric_and_penalty()
    test_dry_run()
    print("ALL 6.5 CPU TESTS PASSED")
