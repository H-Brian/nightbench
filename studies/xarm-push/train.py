"""Paired behavior-cloning fits on 800 xArm Push replay episodes."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor

SEEDS = list(range(31, 39))
CONDITIONS = ["once", "twice", "historical", "top_quarter"]
OUT = Path("fits")


def policy(params, x):
    for w, b in zip(params[:-2:2], params[1:-2:2]):
        x = np.maximum(x @ w + b, 0.0)
    return np.clip(x @ params[-2] + params[-1], -1.0, 1.0)


def read_model(name, seed):
    with np.load(OUT / f"{name}-{seed}.npz") as f:
        return [f[f"arr_{i}"] for i in range(len(f.files))]


def split(seed):
    order = np.random.default_rng(seed + 3100).permutation(800)
    return np.split(order, [508, 640, 772])


def fit_network(x, y, ids, seed, name):
    rng = np.random.default_rng(seed + 8001)
    net = MLPRegressor(
        hidden_layer_sizes=(96, 96, 96),
        learning_rate_init=0.001,
        batch_size=128,
        alpha=0.0001,
        solver="adam",
        random_state=seed,
        shuffle=False,
    )
    tx = x[ids].reshape(-1, x.shape[-1])
    ty = y[ids].reshape(-1, 3)
    for epoch in range(80):
        draws = rng.integers(len(tx), size=3200)
        net.partial_fit(tx[draws], ty[draws])
    assert net.t_ == 256000 and len(net.loss_curve_) == 80 and net._optimizer.t == 2000
    w = [z for pair in zip(net.coefs_, net.intercepts_) for z in pair]
    assert np.allclose(policy(w, x[0]), net.predict(x[0]).clip(-1, 1))
    np.savez(OUT / f"{name}-{seed}.npz", *w)
    pred = policy(w, x)
    err = np.mean(np.abs(pred - y), axis=(1, 2))
    assert np.isfinite(err).all()
    return err


def fit(seed):
    with np.load("features.npz") as v:
        x, y, score, mult = (v[k] for k in ["x", "y", "ret", "reps"])
    base, a, b, keep = split(seed)
    train = np.r_[base, a]
    flip = np.r_[base, b]
    test = np.r_[b, keep]
    altrecords = np.r_[a, keep]
    assert len(train) == 640 and len(test) == 160 and not set(train) & set(test)
    sets = {
        "once": train,
        "twice": np.tile(train, 2),
        "historical": np.r_[train, train[mult[train] == 2]],
        "top_quarter": train[np.argsort(-score[train])[:160]],
        "swapped": flip,
    }
    metrics = {}
    all_errors = {}
    for name, ids in sets.items():
        err = fit_network(x, y, ids, seed, name)
        all_errors[name] = err
        metrics[name] = {
            "entries": len(ids),
            "unique": len(np.unique(ids)),
            "mean_return": float(score[ids].mean()),
            "train_mae": float(err[np.unique(ids)].mean()),
            "unseen_mae": float(err[test if name != "swapped" else altrecords].mean()),
        }
    # Compare identical policy and test size. Counterbalance the test identities
    # across two models by swapping A/B, so difficulty is held fixed in aggregate.
    clean = [all_errors["once"][test], all_errors["swapped"][altrecords]]
    leaked = [all_errors["once"][altrecords], all_errors["swapped"][test]]
    metrics["exam"] = {
        "clean": float(np.mean(clean)),
        "leaky": float(np.mean(leaked)),
        "n_seen": 132,
        "n_held_out": 28,
    }
    (OUT / f"metrics-{seed}.json").write_text(json.dumps(metrics, indent=2))
    np.savez(OUT / f"errors-{seed}.npz", **all_errors)
    print(seed, metrics, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv("JOBS", "8"))) as p:
        list(p.map(fit, SEEDS))
