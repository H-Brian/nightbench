"""Exploratory checks added after the main tests. No retraining or retuning."""

import json
from pathlib import Path
import numpy as np
from audit import radius, score, read, M, B, N


def coverage(blocks):
    # How far could a previously unseen position be from the closest available example?
    grid = np.arange(160, 396) / 10
    out = {}
    for m in M:
        x = np.array([[t["cm"][str(k)] for k in t[m]] for t in blocks])
        nearest = np.abs(grid[None, :, None] - x[:, None, :]).min(2)
        out[m] = dict(
            unique_ids=len(
                {k for t in blocks for k in t[m][(0 if m == "before" else 8) :]}
            ),
            mean_worst_gap_cm=round(float(nearest.max(axis=1).mean()), 5),
            mean_over_grid_cm=round(float(nearest.mean()), 5),
        )
    return out


def within(phase):
    hits = {m: [] for m in M}
    totals = []
    for i in range(B):
        for m in M:
            z = read(f"results/{phase}-{i:02d}-{m}.npz")
            r = radius(z["initial"])
            keep = (r >= 16) & (r <= 39.5)
            if m == "before":
                totals.append(int(keep.sum()))
                poses = z["initial"]
            assert np.array_equal(z["initial"], poses)
            y = score(z["height"], z["grip"])[:, 0]
            hits[m].append(int(y[keep].sum()))
    draw = np.random.default_rng(524092).multinomial(B, np.ones(B) / B, size=20000)
    diff = {}
    for m in ["before", "random", "fixed"]:
        d = np.array(hits["gap"]) - hits[m]
        effect = 100 * (draw @ d) / (draw @ totals)
        diff["gap-" + m] = dict(
            delta_pp=round(100 * int(d.sum()) / sum(totals), 5),
            interval_pp=np.round(np.quantile(effect, [0.025, 0.975]), 5).tolist(),
        )
    return dict(
        trials_per_method=sum(totals),
        within_range_hits={k: sum(v) for k, v in hits.items()},
        paired=diff,
    )


def extra(phases=("exact", "archive", "noise")):
    return dict(
        scope="Exploratory. Restrict tests to the true working interval and examine repeated IDs across additions.",
        training={
            k: coverage(t)
            for k, t in json.loads(Path("choices.json").read_text()).items()
        },
        restricted={p: within(p) for p in phases},
    )


if __name__ == "__main__":
    res = extra()
    dest = Path("exploratory.json")
    body = json.dumps(res, indent=1, allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text() != body:
            raise ValueError("Unexpected results")
    else:
        dest.write_text(body)
    for name, re in res["restricted"].items():
        print(name, re["trials_per_method"], re["within_range_hits"])
