"""Matched changes of training subset and input scale in the Nightbench xArm task."""

import os, json, csv, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPRegressor
from features import Tracker
from env import Push

SEEDS = range(71, 81)
STARTS = range(22100, 22180)
OUT = Path("raw")


def predict(weights, x):
    for w, b in zip(weights[:-2:2], weights[1:-2:2]):
        x = np.maximum(0, x @ w + b)
    return np.clip(x @ weights[-2] + weights[-1], -1.0, 1.0)


def fit(x, y, ids, seed, mid, half):
    rng = np.random.default_rng(8001 + seed)
    net = MLPRegressor(
        hidden_layer_sizes=(96, 96, 96),
        learning_rate_init=0.001,
        batch_size=128,
        alpha=0.0001,
        solver="adam",
        random_state=seed,
        shuffle=False,
    )
    tx = ((x[ids] - mid) / half).reshape(-1, 15)
    ty = y[ids].reshape(-1, 3)
    for _ in range(80):
        idx = rng.integers(len(tx), size=3200)
        net.partial_fit(tx[idx], ty[idx])
    assert net.t_ == 256000 and net._optimizer.t == 2000
    wt = [a.copy() for pair in zip(net.coefs_, net.intercepts_) for a in pair]
    reference = predict(wt, (x - mid) / half)
    wt[0] /= half[:, None]
    wt[1] -= mid @ wt[0]
    pred = predict(wt, x)
    assert np.max(abs(reference - pred)) < 1e-10
    return wt, abs(pred - y).mean(axis=(1, 2))


def limits(x):
    lo = x.min(axis=(0, 1))
    hi = x.max(axis=(0, 1))
    assert (hi > lo).all()
    return (hi + lo) / 2, (hi - lo) / 2


def groups(seed, score):
    order = np.random.default_rng(seed + 3100).permutation(800)
    pool = order[:640]
    top = pool[np.argsort(-score[pool])[:160]]
    rng = np.random.default_rng(seed + 93000)
    matched = np.empty_like(top)
    for g in range(8):
        mask = top // 100 == g
        matched[mask] = rng.choice(pool[pool // 100 == g], mask.sum(), replace=False)
    assert np.all(matched // 100 == top // 100)
    random = np.random.default_rng(81000 + seed).choice(pool, 160, replace=False)
    return {
        "all": pool,
        "score": top,
        "random": random,
        "order": matched,
        "train_scale": pool,
        "full_scale": pool,
    }, order[640:]


def trial(e, wt, start):
    e.reset(start)
    tracker = Tracker()
    assert np.allclose(e.d.site("target0").xpos, e.goal)
    ini = float(np.linalg.norm(e.obj - e.goal))
    best = float("inf")
    tot = 0.0
    assert np.isfinite(ini)
    for t in range(25):
        f = tracker.extract(e.state(), e.frame(), t)
        d, r = e.step(predict(wt, f))
        best = min(best, d)
        tot += r
    assert np.isfinite(tot) and not any(w.number for w in e.d.warning)
    return [
        start,
        ini,
        best,
        d,
        int(best <= 0.05),
        int(d <= 0.05),
        tot,
        *tracker.misses,
    ]


def work(seed):
    with np.load("features.npz") as v:
        x, y, ret = [v[k] for k in ("x", "y", "ret")]
    selections, test = groups(seed, ret)
    train = selections["all"]
    at, bt = limits(x[train])
    af, bf = limits(x)
    shifted = int(np.sum((at != af) | (bt != bf)))
    stats = {}
    e = Push()
    try:
        for name, ids in selections.items():
            t = time.time()
            assert len(set(ids)) == len(ids) and not set(ids) & set(test)
            a, b = (
                (at, bt)
                if name == "train_scale"
                else (af, bf)
                if name == "full_scale"
                else (np.zeros(15), np.ones(15))
            )
            wt, err = fit(x, y, ids, seed, a, b)
            stats[name] = dict(
                episodes=ids.tolist(),
                heldout_mae=float(err[test].mean()),
                score=float(ret[ids].mean()),
                later=int((ids >= 400).sum()),
                scale_shifts=shifted,
                mid=a.tolist(),
                half=b.tolist(),
            )
            rows = [trial(e, wt, start) for start in STARTS]
            with (OUT / f"{name}-{seed}.csv").open("w") as f:
                c = csv.writer(f, lineterminator="\n")
                c.writerow(
                    [
                        "seed",
                        "condition",
                        "start",
                        "initial_m",
                        "best_m",
                        "end_m",
                        "success",
                        "finish",
                        "reward",
                        "miss_cube",
                        "miss_target",
                    ]
                )
                c.writerows([[seed, name, *row] for row in rows])
            print(seed, name, len(rows), round(time.time() - t, 2), "s", flush=True)
    finally:
        e.close()
    (OUT / f"fit-{seed}.json").write_text(json.dumps(stats) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv("JOBS", "4"))) as pool:
        list(pool.map(work, SEEDS))
