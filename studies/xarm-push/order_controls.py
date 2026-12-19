"""Exploratory episode-order controls. Reuse the original 100 evaluation layouts."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_sim
from train import OUT, SEEDS, fit_network, split


def groups(seed, ret):
    base, a, _, _ = split(seed)
    pool = np.r_[base, a]
    top = pool[np.argsort(-ret[pool])[:160]]
    late = pool[np.argsort(-pool)[:160]]
    rng = np.random.default_rng(seed + 93000)
    # For each selected episode, draw a distinct random episode from the same
    # 100-ID block in the training pool. A selected episode may draw itself.
    matched = np.empty_like(top)
    for j in range(8):
        mask = top // 100 == j
        matched[mask] = rng.choice(
            pool[pool // 100 == j], size=mask.sum(), replace=False
        )
    assert np.all(matched // 100 == top // 100)
    return top, late, matched


def fit_and_run(seed):
    with np.load("features.npz") as data:
        x, y, ret = (data[k] for k in ("x", "y", "ret"))
    top, late, matched = groups(seed, ret)
    _, _, b, keep = split(seed)
    test = np.r_[b, keep]
    stats = {"top_second_half": int((top >= 400).sum())}
    for name, ids in [("last_160", late), ("block_random", matched)]:
        assert not set(ids) & set(test) and len(np.unique(ids)) == 160
        err = fit_network(x, y, ids, seed, name)
        stats[name] = {
            "mean_return": float(ret[ids].mean()),
            "top_overlap": len(set(top) & set(ids)),
            "unseen_mae": float(err[test].mean()),
            "entries": len(ids),
        }
    (OUT / f"order-{seed}.json").write_text(json.dumps(stats, indent=2) + "\n")
    run_sim.CONDITIONS = ["last_160", "block_random"]
    run_sim.run(seed)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(os.getenv("JOBS", "6"))) as p:
        list(p.map(fit_and_run, SEEDS))
