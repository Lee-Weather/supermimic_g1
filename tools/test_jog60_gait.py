"""CPU regression for F1 link geometry, gait isolation and metric order."""

from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import sys

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "supermimic/src"),
    str(ROOT / "mjlab_research/src/mjlab/utils"),
]
from forward_kinematics import ForwardKinematics
from check_f1_motion_dataset import Sole, DEFAULT_MODEL
from supermimic.jog60_data import labels

# Only the environment startup decorator needs the mjlab runtime. This
# contract test runs the real penalty methods without creating a GPU scene.
events = ModuleType("mjlab.managers.event_manager")
events.requires_model_fields = lambda *names: lambda fn: fn
with patch.dict(sys.modules, {"mjlab.managers.event_manager": events}):
    from supermimic.f60 import Jog60
    from supermimic.f46 import Walk46


def main():
    torch.set_num_threads(2)
    p = ROOT / "datasets/jog_inplace_v0.1/packed"
    sole = Sole(DEFAULT_MODEL)
    m = sole.model
    rows = [0] + [
        m.body(side + "_ankle_roll_link").id - 1 for side in ("left", "right")
    ]
    fk = ForwardKinematics(
        m, torch.arange(1, m.nbody), torch.arange(7, 36), torch.tensor(rows)
    )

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
        motion = SimpleNamespace(
            fk=fk,
            root_pos_w=fields[0],
            joint_pos=fields[2],
            motion_ends=field("motion_ends"),
            motion_names=a["names"].tolist(),
            body_state=lambda ix: fk(*(v[ix] for v in fields)),
        )
    jog = Jog60.__new__(Jog60)
    jog.feet = [1, 2]
    jog.labels, _, jog.support, jog.gate = labels(p, motion)
    jog.forward = jog.labels != 0
    jog.init_geometry(m, motion)
    q = torch.cat(fields[:3], 1).numpy()
    actual = np.empty((len(q), 2))
    for i, x in enumerate(q):
        sole.data.qpos[:] = x
        mj.mj_fwdPosition(m, sole.data)
        z = [
            np.min(v @ sole.data.geom_xmat[g].reshape(3, 3)[2])
            + sole.data.geom_xpos[g, 2]
            for g, v in sole.parts
        ]
        actual[i] = np.min(np.reshape(z, (2, 2)), axis=1)
    error = np.abs(jog.ref_height.numpy() - actual).max()
    print("full mesh FK max error (m)", error)
    assert error < 2e-6

    # Two active frames, one true flight and one single support. Force the
    # old heuristic to call both feet support so any accidental addition shows.
    flight = (jog.forward & ~jog.support.any(1)).nonzero()[0, 0]
    stand = (jog.labels == 0).nonzero()[0, 0]
    single = ((jog.labels == 2) & (jog.support.sum(1) == 1)).nonzero()[0, 0]
    frames = torch.stack([flight, single, stand])
    pos = torch.zeros(3, 3, 3, requires_grad=True)
    rot = torch.eye(3).expand(3, 3, 3, 3).clone()
    # The lumbar link is Y-up in the upright pose.
    rot[:, 0] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    vel = torch.zeros_like(pos)
    vel[:, 1:, 0] = 1.0
    reference = (torch.zeros_like(pos), rot, torch.zeros_like(vel), None)
    jog.torso = jog.waist = jog.waist_roll = 0
    jog.ctx = SimpleNamespace(mean=1.0, scale=1.0)
    jog.legs = jog.kcol = jog.dcol = [0]
    jog.dyn = SimpleNamespace(proc=lambda x: x)
    jog.bounds = torch.tensor([[-1.0, 1.0]])
    jog.kp = jog.kd = jog.limit = jog.stand = jog.load = 1.0
    state = torch.zeros(3, 58)
    args = (
        frames,
        (pos, rot, vel, None),
        reference,
        state,
        state,
        torch.zeros(3, 29),
        torch.zeros(3, 1),
    )
    cost, stats = jog.penalty(*args)
    assert len(stats) == 11 and not stats.requires_grad
    metrics = dict(zip(jog.gait_metric_names, stats[5:], strict=True))
    torch.testing.assert_close(
        stats[0], sum(metrics[k] for k in ("contact", "flight", "landing", "drift"))
    )
    torch.testing.assert_close(metrics["contact"], torch.tensor(0.03 / 3))
    torch.testing.assert_close(cost[1], torch.tensor(0.03))
    torch.testing.assert_close(cost[0], 3 * metrics["flight"])
    assert cost[2] == 0 and metrics["flight"] > 0
    cost.sum().backward()
    assert torch.isfinite(pos.grad).all() and pos.grad[0, 1:, 2].sum() < 0
    walk = Walk46.__new__(Walk46)
    walk.__dict__.update(jog.__dict__)
    old, old_stats = walk.penalty(*args)
    assert len(old_stats) == 5
    torch.testing.assert_close(old, torch.tensor([0.12, 0.12, 0.0]))
    # Loading remains active even during flight. A tilted torso only
    # affects the phase for which the stand gate is open.
    args[5][:, 0] = 1.0
    rot[:, 0] = torch.eye(3)
    loaded, load_stats = jog.penalty(*args)
    assert load_stats[2] > 0 and load_stats[1] > 0
    torch.testing.assert_close(
        loaded - cost, load_stats[2] + torch.tensor([0.0, 0.0, 0.8])
    )
    print("PASS walk/jog isolation, slip, flight gradient, S/L and metrics")


if __name__ == "__main__":
    main()
