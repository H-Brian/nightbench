"""Offline command comparison with pinned two-camera recordings. No robot interface."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from design import MODES
from fetch import stage
from policy import Policy
from recorded import samples


def noise(seed):
    return torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(seed))


def distance(a, b, scale):
    if not (
        a.shape == b.shape == (50, 6) and scale.shape == (6,) and (scale > 0).all()
    ):
        raise ValueError(
            "Need two complete command sequences and positive per-channel scales"
        )
    d = np.abs(a.astype("float64") - b)
    scaled = d / scale
    if not np.isfinite(scaled).all():
        raise ValueError("Invalid comparison")
    return dict(
        first=d[0].tolist(),
        peak=d.max(axis=0).tolist(),
        arm=float(scaled[:, :5].mean()),
        gripper=float(scaled[:, 5].mean()),
    )


def replay(policy, key, observation, actions):
    ep, f, seed = key
    scale = policy.stats["action.std"].numpy()
    row = dict(
        episode=ep, frame=f, seed=seed, scale=scale.tolist(), tests={}, agreement={}
    )
    fixed = noise(seed)
    for mode in (*MODES, "redraw"):
        arg, draw = (
            ("reference", noise(seed + 100_000)) if mode == "redraw" else (mode, fixed)
        )
        result, _ = policy.infer([observation], arg, draw)
        pred = result[0]
        if mode == "reference":
            ref = pred.copy()
        else:
            if mode in ("repeat", "removed"):
                np.testing.assert_array_equal(ref, pred)
            row["tests"][mode] = distance(pred, ref, scale)
        err = distance(pred, actions, scale)
        row["agreement"][mode] = {k: err[k] for k in ("arm", "gripper")}
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    stage(
        a.recordings, a.base, manifest=Path(__file__).with_name("recorded_sources.json")
    )
    policy = Policy(a.recordings, a.base, recorded=True)
    with a.output.open("x") as out:
        for args in samples(a.recordings):
            t = monotonic()
            row = replay(policy, *args)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(args[0], round(monotonic() - t, 2), flush=True)
