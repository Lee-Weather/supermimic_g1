"""exp_sm_f1_6.4b（腰踝双层软边界 + 低摩擦木地板课程 DR）全量 CPU 契约与接线防漏单测。"""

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
    from supermimic.f61 import CONTACT_SLIP_STIFF
    from supermimic.f63b import Jog63b, configure as configure_63b
    from supermimic.f64 import configure as configure_64
    from supermimic.f64b import (
        ANKLE_PITCH_Q_BOX_64B,
        ANKLE_PITCH_TGT_BOX_64B,
        ANKLE_ROLL_Q_BOX_64B,
        ANKLE_ROLL_TGT_BOX_64B,
        CONTACT_SLIP_STIFF_64B,
        FOOT_FRIC_NOMINAL_REF_64B,
        FOOT_FRIC_RANGE_64B,
        FOOT_FRIC_SPIN_MIN_SCALE_64B,
        WAIST_PITCH_Q_BOX_64B,
        WAIST_PITCH_TGT_BOX_64B,
        WAIST_ROLL_Q_BOX_64B,
        WAIST_ROLL_TGT_BOX_64B,
        Jog64b,
        build_leg_load_weights_63b,
        compute_soft_limit_penalties_64b,
        configure as configure_64b,
        labels_61b,
        sample_foot_friction_64b,
        soft_box_excess,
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
    """防漏校验：确保 f46/sim_context/runner/train 全部完整接入 I64B / f64b。"""
    f46_txt = (ROOT / "supermimic/src/supermimic/f46.py").read_text(encoding="utf-8")
    assert 'getattr(cfg, "f64b_group", "")' in f46_txt
    assert '"I64B"' in f46_txt and f46_txt.count('"I64B"') >= 3
    sc_txt = (ROOT / "supermimic/src/supermimic/sim_context.py").read_text(encoding="utf-8")
    assert '"f64b" in env.cfg.events' in sc_txt
    rn_txt = (ROOT / "supermimic/src/supermimic/runners/supermimic_runner.py").read_text(encoding="utf-8")
    assert "f64b_group" in rn_txt and "f64b_seed" in rn_txt and "Jog64b" in rn_txt
    tr_txt = (ROOT / "supermimic/src/supermimic/scripts/train.py").read_text(encoding="utf-8")
    assert "f64b_group" in tr_txt
    print("PASS 6.4b wiring completeness (f46/sim_context/runner/train)")


def test_configure_and_mutex():
    """校验 configure 同步下探 foot_friction=(0.18, 1.10) 且与其它实验严格互斥。"""
    foot_ev = SimpleNamespace(params={"ranges": (0.3, 1.2)})
    a64b = SimpleNamespace(
        env=SimpleNamespace(seed=0, events={"foot_friction": foot_ev}),
        runner=SimpleNamespace(
            f64b_group="J64B",
            f64b_seed=17,
            sampling_mode="return",
            history_length=5,
            actor_obs="proprio",
            tasks=TasksCfg(),
        ),
    )
    with patch.dict(sys.modules, MJ_PATCH):
        configure_64b(a64b)
    assert a64b.runner.tasks.velocity.run_mode is False
    assert a64b.runner.tasks.velocity.command_noise == (0.0, 0.0, 0.0)
    assert a64b.env.events["foot_friction"].params["ranges"] == FOOT_FRIC_RANGE_64B == (0.18, 1.10)
    assert "f64b" in a64b.env.events and a64b.env.seed == 17

    # 互斥检验：f64b 不能与 f63b 或 f64 混用
    bad_pairs = [
        (configure_64b, dict(f64b_group="J64B", f63b_group="J63B", f64b_seed=17)),
        (configure_63b, dict(f64b_group="J64B", f63b_group="J63B", f63b_seed=17)),
        (configure_64b, dict(f64b_group="J64B", f64_group="J64", f64b_seed=17)),
        (configure_64, dict(f64b_group="J64B", f64_group="J64", f64_seed=17)),
    ]
    for fn, kw in bad_pairs:
        bad = SimpleNamespace(
            env=SimpleNamespace(seed=0, events={"foot_friction": SimpleNamespace(params={"ranges": (0.3, 1.2)})}),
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
    print("PASS 6.4b configure (foot_friction=(0.18, 1.10)) & mutex")


def test_soft_limit_box_penalties():
    """校验腰踝双层软边界：安全盒内严格 0、越界单调平滑递增、量级轻度且梯度正常。"""
    assert float(soft_box_excess(torch.tensor(0.0), -0.4, 0.4)) == 0.0
    assert float(soft_box_excess(torch.tensor(-0.4), -0.4, 0.4)) == 0.0
    assert float(soft_box_excess(torch.tensor(0.4), -0.4, 0.4)) == 0.0
    assert abs(float(soft_box_excess(torch.tensor(0.5), -0.4, 0.4)) - 0.1) < 1e-6
    assert abs(float(soft_box_excess(torch.tensor(-0.55), -0.4, 0.4)) - 0.15) < 1e-6

    ap_idx = torch.tensor([4, 10])
    ar_idx = torch.tensor([5, 11])
    wp_idx, wr_idx = 13, 12

    # 1. 安全盒内部与边界处严格为 0
    tgt_in = torch.zeros(4, 29)
    q_in = torch.zeros(4, 29)
    tgt_in[1, ap_idx] = torch.tensor([ANKLE_PITCH_TGT_BOX_64B[0], ANKLE_PITCH_TGT_BOX_64B[1]])
    tgt_in[1, ar_idx] = torch.tensor([ANKLE_ROLL_TGT_BOX_64B[0], ANKLE_ROLL_TGT_BOX_64B[1]])
    tgt_in[1, wp_idx] = WAIST_PITCH_TGT_BOX_64B[1]
    tgt_in[1, wr_idx] = WAIST_ROLL_TGT_BOX_64B[0]
    q_in[2, ap_idx] = torch.tensor([ANKLE_PITCH_Q_BOX_64B[0], ANKLE_PITCH_Q_BOX_64B[1]])
    q_in[2, ar_idx] = torch.tensor([ANKLE_ROLL_Q_BOX_64B[0], ANKLE_ROLL_Q_BOX_64B[1]])
    q_in[2, wp_idx] = WAIST_PITCH_Q_BOX_64B[0]
    q_in[2, wr_idx] = WAIST_ROLL_Q_BOX_64B[1]
    sa0, sw0 = compute_soft_limit_penalties_64b(tgt_in, q_in, ap_idx, ar_idx, wp_idx, wr_idx)
    assert float(sa0.abs().max()) == 0.0 and float(sw0.abs().max()) == 0.0

    # 2. 越界单调增且量级温和（单脚踝 pitch 目标超限 0.10 / 0.25 rad，腰 roll 超限 0.10 rad）
    tgt_out = torch.zeros(3, 29, requires_grad=True)
    q_out = torch.zeros(3, 29)
    with torch.no_grad():
        tgt_out[0, ap_idx[0]] = ANKLE_PITCH_TGT_BOX_64B[1] + 0.10  # 0.56 rad
        tgt_out[1, ap_idx[0]] = ANKLE_PITCH_TGT_BOX_64B[1] + 0.25  # 0.71 rad
        tgt_out[2, wr_idx] = WAIST_ROLL_TGT_BOX_64B[1] + 0.10      # 0.31 rad
        q_out[1, ap_idx[0]] = ANKLE_PITCH_Q_BOX_64B[1] + 0.05      # 0.47 rad
    sa, sw = compute_soft_limit_penalties_64b(tgt_out, q_out, ap_idx, ar_idx, wp_idx, wr_idx)
    assert 0.04 < float(sa[0]) < 0.08
    assert float(sa[1]) > float(sa[0]) * 2.5
    assert float(sa[2]) == 0.0
    assert float(sw[0]) == 0.0 and float(sw[1]) == 0.0
    assert 0.06 < float(sw[2]) < 0.12
    (sa.sum() + sw.sum()).backward()
    assert torch.isfinite(tgt_out.grad).all()
    assert float(tgt_out.grad[0, ap_idx[0]]) > 0.0
    assert float(tgt_out.grad[2, wr_idx]) > 0.0
    print(
        f"PASS 6.4b soft-limit box (in=0.0, ank+0.10={float(sa[0]):.4f}, "
        f"ank+0.25={float(sa[1]):.4f}, waist_r+0.10={float(sw[2]):.4f})"
    )


def test_foot_friction_curriculum_and_apply():
    """校验三阶段低摩擦采样分布统计特性 + _apply_foot_friction 按 env 精确更新与扭转摩擦同比缩放。"""
    torch.manual_seed(2026)
    n = 30000
    s0 = sample_foot_friction_64b(n, 0, "cpu")
    s1 = sample_foot_friction_64b(n, 1, "cpu")
    s2 = sample_foot_friction_64b(n, 2, "cpu")

    assert float(s0.min()) >= 0.40 - 1e-6 and float(s0.max()) <= 1.10 + 1e-6
    assert float(s1.min()) >= 0.22 - 1e-6 and float(s1.max()) <= 1.05 + 1e-6
    wood1 = float((s1 < 0.45).float().mean())
    assert 0.37 < wood1 < 0.43, f"Stage 1 wood share out of range: {wood1}"

    assert float(s2.min()) >= 0.18 - 1e-6 and float(s2.max()) <= 1.05 + 1e-6
    worn2 = float((s2 < 0.25).float().mean())
    wood2 = float(((s2 >= 0.25) & (s2 < 0.45)).float().mean())
    norm2 = float((s2 >= 0.45).float().mean())
    assert 0.13 < worn2 < 0.17, f"Stage 2 worn share: {worn2}"
    assert 0.37 < wood2 < 0.43, f"Stage 2 wood share: {wood2}"
    assert 0.42 < norm2 < 0.48, f"Stage 2 norm share: {norm2}"

    # 测试 _apply_foot_friction 局部掩码与扭转摩擦联动
    hook = object.__new__(Jog64b)
    num_envs, ngeom = 64, 24
    gf = torch.zeros(num_envs, ngeom, 3)
    gf[:, :, 0] = 0.80
    gf[:, :, 1] = 0.005
    gf[:, :, 2] = 0.0001
    hook.model = SimpleNamespace(geom_friction=gf.clone())
    hook.foot_geoms = torch.tensor([5, 6, 11, 12], dtype=torch.long)
    hook.fric_spin_base = hook.model.geom_friction[:, hook.foot_geoms, 1].clone()

    done = torch.zeros(num_envs, dtype=torch.bool)
    done[:32] = True
    hook._apply_foot_friction(done, stage=2)

    # 未 done 的 env 完全不变
    torch.testing.assert_close(hook.model.geom_friction[32:], gf[32:])
    # 非足底 geom 完全不变
    other = [i for i in range(ngeom) if i not in (5, 6, 11, 12)]
    torch.testing.assert_close(hook.model.geom_friction[:, other], gf[:, other])
    # done 的 env 4 个足底 geom 滑动摩擦共享同值，且在 [0.18, 1.05]
    mu_done = hook.model.geom_friction[:32, hook.foot_geoms, 0]
    assert float(mu_done.min()) >= 0.18 - 1e-6 and float(mu_done.max()) <= 1.05 + 1e-6
    torch.testing.assert_close(mu_done, mu_done[:, :1].expand_as(mu_done))
    # 扭转摩擦按 mu / 0.60 缩放（下限 0.25）
    expected_spin = 0.005 * (mu_done / FOOT_FRIC_NOMINAL_REF_64B).clamp(min=FOOT_FRIC_SPIN_MIN_SCALE_64B)
    torch.testing.assert_close(hook.model.geom_friction[:32, hook.foot_geoms, 1], expected_spin)
    print(
        f"PASS 6.4b low-friction DR (S1_wood={wood1:.3f}, "
        f"S2_worn={worn2:.3f}/wood={wood2:.3f}/norm={norm2:.3f})"
    )


def test_gait_slip_and_full_penalty_stats():
    """校验 6.4b 防滑权重升级 (2.5 vs 1.5) 与 penalty 端到端 13 维 stats 对齐。"""
    assert CONTACT_SLIP_STIFF_64B == 2.5 and CONTACT_SLIP_STIFF_64B > CONTACT_SLIP_STIFF

    p, sole, motion = load_motion()
    jnames = list(motion.fk.joint_names)
    legs = torch.tensor([i for i, n in enumerate(jnames) if "_hip_" in n or "_knee_" in n])

    def build_hook(cls):
        h = object.__new__(cls)
        h.labels, _, h.support, h.gate, h.cmd_vx = labels_61b(p, motion)
        h.gate = h.gate.float()
        h.forward = h.labels != 0
        h.feet = torch.tensor([1, 2])
        h.torso = 0
        h.stand = 1.0
        h.load = 1.0
        h.waist = jnames.index("lumbar_pitch_joint")
        h.waist_roll = jnames.index("lumbar_roll_joint")
        h.legs = legs
        h.leg_load_weights = build_leg_load_weights_63b(
            jnames, legs, h.hip_roll_load_scale, h.knee_pitch_load_scale
        )
        h.ankle_pitch_idx = torch.tensor([i for i, n in enumerate(jnames) if n.endswith("_ankle_pitch_joint")])
        h.ankle_roll_idx = torch.tensor([i for i, n in enumerate(jnames) if n.endswith("_ankle_roll_joint")])
        h.init_geometry(sole.model, motion)
        # 构造最小负载计算依赖
        h.ctx = SimpleNamespace(mean=torch.ones(16), scale=torch.zeros(16))
        h.kcol = torch.arange(8)
        h.dcol = torch.arange(8, 16)
        h.kp = torch.full((8,), 100.0)
        h.kd = torch.full((8,), 5.0)
        h.limit = torch.full((8,), 130.0)
        h.bounds = torch.stack([torch.full((8,), -2.0), torch.full((8,), 2.0)], dim=-1)
        h.dyn = SimpleNamespace(proc=lambda x: x)
        return h

    h63b = build_hook(Jog63b)
    h64b = build_hook(Jog64b)

    # 选支撑帧注入水平足滑移速度，验证 6.4b contact 惩罚高于 6.3b
    stance_idx = torch.nonzero(h64b.forward & h64b.support.any(-1), as_tuple=False).squeeze(-1)[:16]
    assert len(stance_idx) == 16
    ref = motion.body_state(stance_idx)
    q = motion.joint_pos[stance_idx]
    dq = motion.joint_vel[stance_idx]
    w, x, y, z = ref[1].unbind(-1)
    rot_m = torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )
    vel_slip = ref[2].clone()
    vel_slip[:, 1, 0] += 0.6
    vel_slip[:, 2, 0] += 0.6
    _, d63 = h63b.gait_penalty(stance_idx, (ref[0], rot_m, vel_slip, ref[3]), ref, q, None, None)
    _, d64 = h64b.gait_penalty(stance_idx, (ref[0], rot_m, vel_slip, ref[3]), ref, q, None, None)
    assert float(d64[0]) > float(d63[0]) + 0.1

    # 端到端 penalty 校验：stats 长度严格对齐 5 + len(gait_metric_names) == 13
    before = torch.cat([q, dq], dim=-1)
    after = torch.cat([q, dq], dim=-1)
    executed = q.clone().detach().requires_grad_(True)
    ctx = torch.zeros(len(stance_idx), 16)
    total, stats = h64b.penalty(stance_idx, (ref[0], rot_m, vel_slip, ref[3]), ref, before, after, executed, ctx)
    assert len(stats) == 5 + len(Jog64b.gait_metric_names) == 13
    assert torch.isfinite(total).all() and torch.isfinite(stats).all()
    total.mean().backward()
    assert torch.isfinite(executed.grad).all()
    print(f"PASS 6.4b slip upgrade ({float(d63[0]):.3f} -> {float(d64[0]):.3f}) & 13-metric penalty grad")


def test_dry_run():
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools/train_f1_64b.py"), "--full", "--dry-run"],
        text=True,
    )
    assert "--runner.f64b-group" in out and "J64B" in out and "Jog64b_scratch_s17_80000" in out
    assert "jog_forward_v0.3" in out
    print("PASS 6.4b launcher dry-run")


if __name__ == "__main__":
    test_wiring_completeness()
    test_configure_and_mutex()
    test_soft_limit_box_penalties()
    test_foot_friction_curriculum_and_apply()
    test_gait_slip_and_full_penalty_stats()
    test_dry_run()
    print("ALL 6.4b CPU TESTS PASSED")
