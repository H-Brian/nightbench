"""Pinned CPU inference. No robot interface. Launch from this directory."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from design import MODES, SCREEN, TOL, xy
from policy import Policy
from scene import PickScene


def compare(a, b):
    d = np.abs(a.astype("float64") - b)
    return dict(
        first=d[0].tolist(),
        peak=d.max(axis=0).tolist(),
        changed_steps=int((d.max(axis=1) > TOL).sum()),
    )


def screen(policy, output):
    sim = PickScene()
    try:
        with output.open("w") as log:
            for seed in SCREEN:
                start = time.monotonic()
                obs = sim.reset(seed, xy(seed))
                noise = torch.randn(
                    (1, 50, 32), generator=torch.Generator().manual_seed(seed)
                )
                row = dict(seed=seed, xy=xy(seed), tests={}, trace={})
                for mode in MODES:
                    commands, _ = policy.infer([obs], mode, noise)
                    space = sim.env.action_space
                    y = np.clip(commands[0], space.low, space.high)
                    row["trace"][mode] = policy.trace
                    if mode == "reference":
                        ref = y
                    else:
                        row["tests"][mode] = compare(ref, y)
                        if mode in ("repeat", "removed"):
                            np.testing.assert_array_equal(ref, y)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(
                    seed,
                    round(time.monotonic() - start, 2),
                    {k: round(max(v["peak"]), 7) for k, v in row["tests"].items()},
                    flush=True,
                )
    finally:
        sim.close()


if __name__ == "__main__":
    import sys

    screen(Policy(Path(sys.argv[1]), Path(sys.argv[2])), Path(sys.argv[3]))
