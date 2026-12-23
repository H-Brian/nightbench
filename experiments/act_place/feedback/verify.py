"""Replay clean policies and inspect the last opposing grasp on missed placements."""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sprint import SEEDS, evaluate


def read_rows(kind, seed):
    if kind in ("clock", "joints"):
        path = "trials.csv" if kind == "clock" else "without_clock.csv"
    elif "--local" in sys.argv:
        with open(f"feedback/{kind}.0_{seed}.csv") as f:
            return {int(a[3]): a[4:] for a in csv.reader(f)}
    else:
        path = "feedback/results.csv"
    with Path(path).open() as f:
        return {
            int(r["scene"]): list(r.values())[(-7 if "visible" in r else -4) :]
            for r in csv.DictReader(f)
            if r["mode"] == "0"
            and int(r["seed"]) == seed
            and r.get("sensors", kind) == kind
        }


def check(kind):
    counts = Counter()
    for seed in SEEDS:
        expected = read_rows(kind, seed)
        rows, traces = evaluate(kind, "0", seed, audit=True)
        assert len(expected) == len(rows) == 32
        for a in rows:
            x = traces[a[3]]
            ref = expected[a[3]]
            assert list(map(str, a[4 : 4 + len(ref)])) == ref, (a, ref)
            if a[6]:
                continue
            counts["miss"] += 1
            if x[-1, 1] > 0.03:
                counts["ended outside"] += 1
            if (abs(x[-15:, 0]) >= 0.005).any():
                counts["height failed"] += 1
            if (x[-15:, 1] > 0.03).any():
                counts["horizontal failed"] += 1
            if (x[-15:, 3] <= 0.35).any():
                counts["opening failed"] += 1
            if x[-15:, 2].any():
                counts["grasp failed"] += 1
            g = np.flatnonzero(x[:, 2])
            if not len(g) or g[-1] == len(x) - 1:
                continue
            if x[g[-1], 1] <= 0.03:
                counts["last grasp inside"] += 1
                if x[-1, 1] > 0.03:
                    counts["inside then outside"] += 1
    print(kind, "96 exact replays", dict(counts), flush=True)


if __name__ == "__main__":
    for kind in ("history", "both", "clock", "joints"):
        check(kind)
