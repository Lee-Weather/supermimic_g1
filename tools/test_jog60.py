"""CPU contract test for the real SL46 checkpoint and the packed reset sampler."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supermimic/src"))
from supermimic.jog60_data import balance, expand_actor, labels, reset_table


def net(x, state, name):
    for i in range(0, 13, 3):
        key = f"{name}.{i}"
        x = F.linear(x, state[key + ".weight"], state[key + ".bias"])
        if i < 12:
            norm = f"{name}.{i + 1}"
            x = F.gelu(
                F.layer_norm(
                    x, (x.shape[-1],), state[norm + ".weight"], state[norm + ".bias"]
                )
            )
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-init", type=Path)
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(2)
    p = ROOT / "datasets/jog_inplace_v0.1/packed"
    motion = SimpleNamespace(
        motion_ends=torch.from_numpy(np.load(p / "motion_ends.npy")),
        motion_names=json.loads((p / "motion_names.json").read_text()),
        root_pos_w=np.load(p / "root_pos_w.npy"),
    )
    phase, source, support, gate = labels(p, motion)
    assert not motion.jog_commands[:, :3].any()
    assert not gate[motion.jog_commands[:, 3].bool()].any()
    assert not set(source.tolist()).intersection({8, 19, 20, 25})
    for clip in torch.tensor_split(phase, motion.motion_ends[:-1].long()):
        assert torch.unique_consecutive(clip).tolist() == [0, 1, 2, 3, 0]
    bins = len(phase) // 10 + 1
    groups, targets, phases = reset_table(phase, source, bins, motion.motion_ends)
    bounds = torch.arange(bins + 1) * (len(phase) - 2) // bins
    lo, hi = bounds[:-1], bounds[1:] - 1
    # Independent check against every exclusive boundary including the final one.
    ends = motion.motion_ends.long()[None, :]
    unsafe = ((lo[:, None] < ends) & (hi[:, None] + 20 >= ends)).any(1)
    valid = groups.bool().any(1)
    assert not valid[unsafe].any()
    assert torch.equal(valid, ~unsafe & (phase[lo] == phase[hi]))
    print("valid bins", int(valid.sum()), "unsafe admitted", int(valid[unsafe].sum()))

    for t, expected in zip(
        targets,
        [[0.15, 0.15, 0.55, 0.15], [0.1, 0.1, 0.7, 0.1], [0.15, 0.2, 0.45, 0.2]],
    ):
        probs = balance(torch.rand(len(groups)), groups, t)
        assert not probs[unsafe].any()
        total = torch.zeros(4).scatter_add_(0, phases, probs)
        torch.testing.assert_close(total, torch.tensor(expected))
        torch.testing.assert_close(groups.T @ probs, t)
    original = torch.load(
        next((ROOT / "models").glob("*SL46*/actor_0040000.pt")),
        map_location="cpu",
        weights_only=True,
    )
    state = expand_actor(original)
    hist = torch.randn(12, 465)
    goal = torch.zeros(12, 3)

    def predict(s, cmd):
        prefix = "goal_normalizers.velocity."
        cmd = (cmd - s[prefix + "_mean"]) / (s[prefix + "_std"] + 1e-2)
        latent = net(cmd, s, "encoders.velocity").tanh()
        return net(torch.cat([latent, hist], 1), s, "decoder")

    before = predict(original, goal)
    mode = torch.zeros(12, 1)
    after = predict(state, torch.cat([goal, mode], 1))
    torch.testing.assert_close(before, after, atol=1e-5, rtol=0)
    first = state["encoders.velocity.0.weight"].requires_grad_()
    predict(state, torch.cat([goal, mode + 1], 1)).square().mean().backward()
    grad = first.grad[:, 3].norm().item()
    assert 0 < grad < float("inf")
    print(
        "PASS modes, sampling, actor max diff",
        float((before - after).abs().max()),
        "mode grad",
        grad,
    )
    if args.save_init:
        args.save_init.parent.mkdir(exist_ok=True, parents=True)
        torch.save({k: v.detach() for k, v in state.items()}, args.save_init)


if __name__ == "__main__":
    main()
