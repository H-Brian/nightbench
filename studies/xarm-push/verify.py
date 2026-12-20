"""Verify recorded error arrays from model weights with real inputs and check CSV summaries."""

import json
from pathlib import Path

import numpy as np

from order_controls import groups
from train import SEEDS, policy, read_model, split


def test():
    with np.load("features.npz") as z:
        x = z["x"]
        y = z["y"]
        ret = z["ret"]
        reps = z["reps"]
    for seed in SEEDS:
        base, a, b, u = split(seed)
        train = np.r_[base, a]
        orders = {
            "once": train,
            "twice": np.tile(train, 2),
            "historical": np.r_[train, train[reps[train] == 2]],
            "top_quarter": train[np.argsort(-ret[train])[:160]],
            "random_quarter": np.random.default_rng(81000 + seed).choice(
                train, size=160, replace=False
            ),
            "swapped": np.r_[base, b],
        }
        stats = json.loads(Path(f"fits/metrics-{seed}.json").read_text())
        stats["random_quarter"] = json.loads(
            Path(f"fits/control-{seed}.json").read_text()
        )
        ranked, late, matched = groups(seed, ret)
        assert np.array_equal(ranked, orders["top_quarter"])
        orders.update(last_160=late, block_random=matched)
        stats.update(json.loads(Path(f"fits/order-{seed}.json").read_text()))
        for name, ids in orders.items():
            hold = np.r_[b, u] if name != "swapped" else np.r_[a, u]
            m = stats[name]
            assert len(hold) == 160 and not set(ids) & set(hold)
            assert len(ids) == m["entries"] and len(np.unique(ids)) == m.get(
                "unique", 160
            )
            assert np.isclose(m["mean_return"], np.mean(ret[ids]))
            w = read_model(name, seed)
            err = np.mean(abs(policy(w, x) - y), axis=(1, 2))
            if name in ("last_160", "block_random"):
                assert m["top_overlap"] == len(set(ids) & set(ranked))
                assert np.isclose(np.mean(err[hold]), m["unseen_mae"])
                continue
            path = (
                Path("fits") / f"errors-{seed}.npz"
                if name != "random_quarter"
                else Path("fits") / f"control-errors-{seed}.npz"
            )
            with np.load(path) as saved:
                assert np.allclose(
                    err,
                    saved[name if name != "random_quarter" else "err"],
                    atol=1e-9,
                    rtol=0,
                )
            assert np.isclose(np.mean(err[hold]), m["unseen_mae"])
    print("All 64 fits and their evaluation sets pass.")


if __name__ == "__main__":
    test()
