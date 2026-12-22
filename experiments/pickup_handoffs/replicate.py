"""Fresh-block early-switch study at lower assistance frequency."""

from run import setup, clip, predict, rollout, train, digest, fit, source, valid
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json
from pathlib import Path
import argparse


def block(task):
    b, dest = task
    e, bank, other = setup()
    rng = np.random.default_rng(903000 + b)
    ids = rng.choice(50, 6, replace=False)
    first = fit(bank, ids)
    seeds = np.arange(910000 + 100 * b, 910018 + 100 * b)
    base = [rollout(e, s, first, teacher=True) for s in seeds]
    gaps = [
        float(
            np.mean(
                np.abs(
                    clip(e, predict(first, x[0]))[136:]
                    - clip(e, predict(other, x[0]))[136:]
                )
            )
        )
        for _, x, _ in base
    ]
    sel = np.zeros(18, bool)
    sel[np.argsort(-np.array(gaps), kind="stable")[:2]] = True
    placebo = np.zeros(18, bool)
    placebo[rng.choice(np.flatnonzero(~sel), 2, replace=False)] = True
    demos = [
        rollout(e, s, first, teacher=True, other=other, cut=96) if sel[i] else base[i]
        for i, s in enumerate(seeds)
    ]
    assert all(np.array_equal(r[2][:96], c[2][:96]) for r, c in zip(demos, base))
    x = np.stack([d[1] for d in demos])
    y = np.stack([d[2] for d in demos])
    old = valid(sel, placebo, 96, "keep")
    full = np.ones_like(old)
    equal = full.copy()
    equal[placebo, 3] = False
    assert np.array_equal(old.sum(0), equal.sum(0))
    models = {
        name: train(x, y, w)
        for name, w in [("keep", old), ("restore", full), ("replace", equal)]
    }
    last = train(np.stack([d[1] for d in base]), np.stack([d[2] for d in base]), full)[
        126
    ]
    models["original"] = {**models["keep"], 126: last}
    for model in models.values():
        assert digest({**model, 126: models["keep"][126]}) == digest(models["keep"])
    rows = []
    for seed in range(920000 + 100 * b, 920032 + 100 * b):
        prefix = None
        for name, m in models.items():
            rec, _, cmds = rollout(e, seed, m)
            if prefix is None:
                prefix = cmds[:126]
            assert np.array_equal(cmds[:126], prefix)
            rows.append(dict(rec, method=name))
    info = dict(
        block=b,
        teacher_ids=ids.tolist(),
        disagreement=gaps,
        selected=seeds[sel].tolist(),
        placebo=seeds[placebo].tolist(),
        base=[base[i][0] for i in np.flatnonzero(sel)],
        switched=[demos[i][0] for i in np.flatnonzero(sel)],
        test=rows,
        models={k: digest(m) for k, m in models.items()},
    )
    (dest / f"block-{b:02d}.json").write_text(
        json.dumps(info, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return b


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use ordinary Python without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("fresh"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--blocks", type=int, nargs="+", default=list(range(16)))
    a = p.parse_args()
    source()
    a.out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for n in pool.map(block, [(b, a.out) for b in a.blocks]):
            print("Finished block", n, flush=True)
