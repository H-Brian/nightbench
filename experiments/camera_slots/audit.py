"""Exploratory only. Test two colors under the same mask and two parameter formats."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from design import xy
from policy import Policy
from run import compare
from scene import PickScene


def audit(policy, sim, seed):
    obs = sim.reset(seed, xy(seed))
    noise = torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(seed))
    space = sim.env.action_space
    out = {}

    def clipped(mode):
        cmd, raw = policy.infer([obs], mode, noise)
        return np.clip(cmd[0], space.low, space.high), raw

    ref, _ = clipped("reference")
    m, raw = clipped("masked")
    w, raw2 = clipped("masked_white")
    out["absent_vs_masked"] = compare(ref, m)
    out["masked_black_vs_white"] = compare(m, w)
    out["max_raw_color_difference"] = float(np.max(np.abs(raw - raw2)))
    return out


if __name__ == "__main__":
    policy = Policy(Path(sys.argv[1]), Path(sys.argv[2]))
    sim = PickScene()
    try:
        with Path(sys.argv[3]).open("w") as f:
            for mode in ("default", "float32"):
                if mode == "float32":
                    policy.model.float()
                counts = Counter(str(q.dtype) for q in policy.model.parameters())
                for seed in (101, 102, 103):
                    r = dict(
                        seed=seed,
                        params=counts,
                        precision=mode,
                        **audit(policy, sim, seed),
                    )
                    print(json.dumps(r, allow_nan=False), file=f, flush=True)
                    print(
                        mode,
                        seed,
                        counts,
                        max(r["absent_vs_masked"]["peak"]),
                        r["max_raw_color_difference"],
                        flush=True,
                    )
    finally:
        sim.close()
