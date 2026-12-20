"""Exploratory size-matched comparison added after the initial run had started."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_sim
from train import OUT, SEEDS, fit_network, split


def run(seed):
    with np.load("features.npz") as v:
        x, y, score = (v[k] for k in ["x", "y", "ret"])
    base, a, b, keep = split(seed)
    pool = np.r_[base, a]
    test = np.r_[b, keep]
    small = np.random.default_rng(81000 + seed).choice(pool, size=160, replace=False)
    assert not set(small) & set(test) and len(np.unique(small)) == 160
    err = fit_network(x, y, small, seed, "random_quarter")
    np.savez(OUT / f"control-errors-{seed}.npz", err=err)
    metrics = {
        "entries": len(small),
        "unique": len(small),
        "mean_return": float(score[small].mean()),
        "train_mae": float(err[small].mean()),
        "unseen_mae": float(err[test].mean()),
    }
    (OUT / f"control-{seed}.json").write_text(json.dumps(metrics, indent=2))
    run_sim.CONDITIONS = ["random_quarter"]
    run_sim.run(seed)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(os.getenv("JOBS", "4"))) as p:
        list(p.map(run, SEEDS))
