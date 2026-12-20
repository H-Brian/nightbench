"""Closed-loop primary comparison. The model sees each simulated state after 50 steps."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from design import SCREEN, TOL, TRIAL, xy
from policy import Policy
from scene import PickScene


def pairs(policy, seed, start):
    sims = [PickScene(), PickScene()]
    try:
        obs = [s.reset(seed, xy(seed)) for s in sims]
        for a, b in zip(*obs, strict=True):
            np.testing.assert_array_equal(a, b)
        for name in ("qpos", "qvel", "ctrl"):
            np.testing.assert_array_equal(*[getattr(s.env.data, name) for s in sims])
        generator = torch.Generator().manual_seed(seed)
        modes = ("reference", "black")
        for chunk in range(12):
            noise = torch.randn((1, 50, 32), generator=generator)
            for i, mode in enumerate(modes):
                predictions, _ = policy.infer([obs[i]], mode, noise)
                obs[i] = sims[i].step(predictions[0])
            print(
                "plan", seed, chunk + 1, round(time.monotonic() - start, 2), flush=True
            )
        row = dict(seed=seed, xy=xy(seed), identical_reset=True)
        for mode, sim in zip(modes, sims, strict=True):
            row[mode] = dict(**sim.metrics(), final_hold_steps=sim.hold)
        return row
    finally:
        for s in sims:
            s.close()


def require_controls(path):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["seed"] for r in data] == list(SCREEN)
    assert all(
        max(r["tests"][k]["peak"]) == 0 for r in data for k in ("removed", "repeat")
    )
    assert any(max(r["tests"]["black"]["peak"]) > TOL for r in data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--limit", type=int, default=len(TRIAL))
    args = p.parse_args()
    assert 1 <= args.limit <= len(TRIAL)
    require_controls(args.directory / "screen.jsonl")
    start = time.monotonic()
    policy = Policy(args.weights, args.base)
    print(Counter(str(q.dtype) for q in policy.model.parameters()), flush=True)
    dest = args.directory / "paired.jsonl"
    done = (
        [json.loads(line)["seed"] for line in dest.read_text().splitlines()]
        if dest.exists()
        else []
    )
    assert done == list(TRIAL[: len(done)])
    for seed in TRIAL[len(done) : args.limit]:
        row = pairs(policy, seed, start)
        with dest.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
