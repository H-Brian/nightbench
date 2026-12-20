"""CPU-only closed-loop trials. Each policy faces the same table arrangements."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from env import Push
from features import Tracker
from train import CONDITIONS, SEEDS, policy, read_model

STARTS = list(range(10100, 10200))


def trial(e, w, k):
    e.reset(k)
    tr = Tracker()
    first = np.linalg.norm(e.obj - e.goal)
    assert np.allclose(e.d.site("target0").xpos, e.goal)
    start = e.state()
    dist = []
    total = 0
    for t in range(25):
        f = tr.extract(e.state(), e.frame(), t)
        if t == 0:
            be = np.linalg.norm(tr.block - e.obj[:2])
            ge = np.linalg.norm(tr.goal - e.goal[:2]) if tr.goal is not None else np.nan
        a = policy(w, f)
        d, r = e.step(a)
        dist.append(d)
        total += r
    assert np.isfinite(total) and not any(w.number for w in e.d.warning)
    return [
        k,
        float(first),
        float(min(dist)),
        float(dist[-1]),
        int(min(dist) <= 0.05),
        int(dist[-1] <= 0.05),
        float(total),
        be,
        ge,
        *tr.misses,
        *start,
    ]


def run(seed):
    e = Push()
    try:
        for name in CONDITIONS:
            w = read_model(name, seed)
            records = [trial(e, w, k) for k in STARTS]
            p = Path("trials") / f"{name}-{seed}.csv"
            with p.open("w") as stream:
                c = csv.writer(stream)
                c.writerow(
                    [
                        "start",
                        "initial_m",
                        "best_m",
                        "end_m",
                        "success",
                        "end_success",
                        "return",
                        "start_block_err_m",
                        "start_goal_err_m",
                        "miss_block",
                        "miss_goal",
                        "grip_x",
                        "grip_y",
                        "grip_z",
                        "knuckle",
                    ]
                )
                c.writerows(records)
            print(seed, name, np.nanmean(records, axis=0)[:11], flush=True)
    finally:
        e.close()


if __name__ == "__main__":
    Path("trials").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv("JOBS", "8"))) as p:
        list(p.map(run, SEEDS))
