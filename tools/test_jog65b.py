"""exp_sm_f1_6.5b（基于 6.3b 80k 热启的 30k 温和腰踝软边界微调）全量 CPU 契约与接线防漏单测。"""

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
    from supermimic.f63b import configure as configure_63b
    from supermimic.f64b import ANKLE_TGT_WEIGHT_64B, WAIST_TGT_WEIGHT_64B
    from supermimic.f65 import configure as configure_65
    from supermimic.f65b import (
        ANKLE_PITCH_Q_BOX_65B,
        ANKLE_PITCH_TGT_BOX_65B,
        ANKLE_ROLL_Q_BOX_65B,
        ANKLE_ROLL_TGT_BOX_65B,
        ANKLE_TGT_WEIGHT_65B,
        LR_SCHEDULE_65B,
        WAIST_PITCH_Q_BOX_65B,
        WAIST_PITCH_TGT_BOX_65B,
        WAIST_ROLL_Q_BOX_65B,
        WAIST_ROLL_TGT_BOX_65B,
        WAIST_TGT_WEIGHT_65B,
        Jog65b,
        actor_lr_for_65b,
        build_leg_load_weights_63b,
        compute_soft_limit_penalties_65b,
        configure as configure_65b,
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
    f46_txt = (ROOT / "supermimic/src/supermimic/f46.py").read_text(encoding="utf-8")
    assert 'getattr(cfg, "f65b_group", "")' in f46_txt
    assert '"I65B"' in f46_txt and f46_txt.count('"I65B"') >= 3
    sc_txt = (ROOT / "supermimic/src/supermimic/sim_context.py").read_text(encoding="utf-8")
    assert '"f65b" in env.cfg.events' in sc_txt
    rn_txt = (ROOT / "supermimic/src/supermimic/runners/supermimic_runner.py").read_text(encoding="utf-8")
    assert "f65b_group" in rn_txt and "f65b_parent" in rn_txt and "Jog65b" in rn_txt
    tr_txt = (ROOT / "supermimic/src/supermimic/scripts/train.py").read_text(encoding="utf-8")
    assert "f65b_group" in tr_txt
    print("PASS 6.5b wiring completeness (f46/sim_context/runner/train)")


def test_configure_and_mutex():
    foot_ev = SimpleNamespace(params={"ranges": (0.3, 1.2)})
    a65b = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={"foot_friction": foot_ev}),
        runner=SimpleNamespace(
            f65b_group="J65B",
            f65b_parent="some_parent_dir",
            f65b_seed=17,
            sampling_mode="return",
            history_length=5,
            actor_obs="proprio",
            tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_65b(a65b)
    assert a65b.runner.tasks.velocity.run_mode is False
    assert a65b.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    # 保持默认摩擦不变，吸取 6.4b 教训
    assert a65b.env.events["foot_friction"].params["ranges"] == (0.3, 1.2)
    assert "f65b" in a65b.env.events and a65b.env.seed == 17

    # 必须提供 f65b_parent，且互斥检查严格生效
    bad_cases = [
        (configure_65b, dict(f65b_group="J65B", f65b_parent="", f65b_seed=17)),
        (configure_65b, dict(f65b_group="J65B", f65b_parent="p", f63b_group="J63B", f65b_seed=17)),
        (configure_63b, dict(f65b_group="J65B", f65b_parent="p", f63b_group="J63B", f63b_seed=17)),
        (configure_65, dict(f65b_group="J65B", f65b_parent="p", f65_group="J65", f65_seed=17)),
    ]
    for fn, kw in bad_cases:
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
    print("PASS 6.5b configure (468D, default friction, parent required) & mutex")


def test_lr_explore_softbox_and_penalty():
    # 1. 微调学习率与解冻首拍切换逻辑
    assert actor_lr_for_65b(0) == 5e-5
    assert actor_lr_for_65b(12000) == 3e-5
    assert actor_lr_for_65b(22000) == 1.5e-5
    assert actor_lr_for_65b(160, smoke=True) == 1.5e-5
    assert ANKLE_TGT_WEIGHT_65B < ANKLE_TGT_WEIGHT_64B * 0.6
    assert WAIST_TGT_WEIGHT_65B < WAIST_TGT_WEIGHT_64B * 0.7

    # 2. explore 绝不注入随机探索噪声
    hook = object.__new__(Jog65b)
    act = torch.randn(8, 29)
    torch.testing.assert_close(hook.explore(act), act)

    # 3. current_lr 初始化为 5e-5（直接由 policy_learner 读取），12k / 22k 按表自动衰减
    called = []
    pl = SimpleNamespace(set_actor_lr=lambda lr: called.append(lr))
    hook.smoke = False
    hook.current_lr = LR_SCHEDULE_65B[0][1]
    assert float(hook.current_lr) == 5e-5
    hook.maybe_update_lr(500, pl)
    hook.maybe_update_lr(12000, pl)
    hook.maybe_update_lr(22000, pl)
    assert called == [3e-5, 1.5e-5], called

    # 4. 温和软边界：盒内严格 0、越界轻度递增
    ap_idx = torch.tensor([4, 10])
    ar_idx = torch.tensor([5, 11])
    tgt_in = torch.zeros(2, 29)
    q_in = torch.zeros(2, 29)
    tgt_in[1, ap_idx] = torch.tensor(ANKLE_PITCH_TGT_BOX_65B)
    tgt_in[1, ar_idx] = torch.tensor(ANKLE_ROLL_TGT_BOX_65B)
    tgt_in[1, 13] = WAIST_PITCH_TGT_BOX_65B[1]
    tgt_in[1, 12] = WAIST_ROLL_TGT_BOX_65B[0]
    q_in[1, ap_idx] = torch.tensor(ANKLE_PITCH_Q_BOX_65B)
    q_in[1, ar_idx] = torch.tensor(ANKLE_ROLL_Q_BOX_65B)
    q_in[1, 13] = WAIST_PITCH_Q_BOX_65B[0]
    q_in[1, 12] = WAIST_ROLL_Q_BOX_65B[1]
    sa0, sw0 = compute_soft_limit_penalties_65b(tgt_in, q_in, ap_idx, ar_idx, 13, 12)
    assert float(sa0.abs().max()) == 0.0 and float(sw0.abs().max()) == 0.0

    # 5. 端到端 penalty 13 维对齐与可微性
    p, sole, motion = load_motion()
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])
    hook.labels, _, hook.support, hook.gate, hook.cmd_vx = labels_61b(p, motion)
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
        jnames, legs, hook.hip_roll_load_scale, hook.knee_pitch_load_scale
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

    idx = torch.nonzero(hook.forward, as_tuple=False).squeeze(-1)[:16]
    ref = motion.body_state(idx)
    q_ref = motion.joint_pos[idx]
    dq_ref = motion.joint_vel[idx]
    w, x, y, z = ref[1].unbind(-1)
    rot_m = torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )
    before = torch.cat([q_ref, dq_ref], dim=-1)
    after = torch.cat([q_ref, dq_ref], dim=-1)
    executed = q_ref.clone().detach().requires_grad_(True)
    total, stats = hook.penalty(idx, (ref[0], rot_m, ref[2], ref[3]), ref, before, after, executed, torch.zeros(16, 16))
    assert len(stats) == 5 + len(Jog65b.gait_metric_names) == 13
    assert torch.isfinite(total).all() and torch.isfinite(stats).all()
    total.mean().backward()
    assert torch.isfinite(executed.grad).all()
    print(f"PASS 6.5b LR={LR_SCHEDULE_65B}, no-explore, gentle soft-box & 13-metric penalty grad")


def test_dry_run():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_65b.py"), "--full", "--dry-run"],
        text=True,
    )
    assert "--runner.f65b-group" in out and "J65B" in out and "Jog65b_ft63b_s17_30000" in out
    assert "--runner.f65b-parent" in out and "2026-12-17_07-33-27" in out and "80000" in out
    print("PASS 6.5b launcher dry-run")


if __name__ == "__main__":
    test_wiring_completeness()
    test_configure_and_mutex()
    test_lr_explore_softbox_and_penalty()
    test_dry_run()
    print("ALL 6.5b CPU TESTS PASSED")
