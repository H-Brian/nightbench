"""Check the fixed trial positions with an independent, privileged controller."""

import json

import numpy as np

from design import TRIAL, xy
from scene import PickScene
from src.controller import ScriptedPickPlace


def control(sim, seed):
    e = sim.env
    step = e.step
    snapshot = sim.reset(seed, xy(seed))
    actions = []

    def record(action):
        if not actions:
            for a, b in zip(snapshot, sim._read(), strict=True):
                np.testing.assert_array_equal(a, b)
        actions.append(np.asarray(action, dtype=np.float32).copy())
        return step(action)

    e.step = record
    try:
        ScriptedPickPlace(e).run(
            cube_xy=xy(seed), side="left", seed=seed, place=False, max_retries=1
        )
    finally:
        e.step = step
    sim.reset(seed, xy(seed))
    sim.step(actions[:600])
    return dict(seed=seed, xy=xy(seed), control=sim.metrics())


if __name__ == "__main__":
    sim = PickScene()
    try:
        for seed in TRIAL:
            print(json.dumps(control(sim, seed), allow_nan=False), flush=True)
    finally:
        sim.close()
