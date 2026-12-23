"""Verify the matching and tabulate outcomes. Only needs Python."""

import csv
from pathlib import Path
import sys
from statistics import median
from collections import Counter

PRIMARY = ["0", "5", "fix_5", "-5", "fix_-5", "mix", "fix_mix"]
LARGE = ["12", "fix_12", "-12", "fix_-12"]


def summarize(path, order):
    data = {}
    for r in csv.DictReader(open(path)):
        s, i = int(r["seed"]), int(r["scene"])
        key = (s, i)
        assert (
            7000 + [101, 202, 303].index(s) * 100
            <= i
            < 7032 + [101, 202, 303].index(s) * 100
        )
        lift, near, ok = map(int, [r["lift"], r["carry"], r["place"]])
        assert {lift, near, ok} <= {0, 1} and (
            not ok or (lift and near and float(r["mm"]) <= 30.0001)
        )
        assert key not in data.setdefault(r["mode"], {})
        data[r["mode"]][key] = (lift, near, ok, float(r["mm"]))
    assert set(data) == set(order)
    print("condition  lifted  carried  placed  by seed  median final mm")
    for name in order:
        g = data[name]
        assert g.keys() == data[order[0]].keys() and len(g) == 96
        print(
            name,
            *[sum(v[j] for v in g.values()) for j in range(3)],
            [sum(v[2] for k, v in g.items() if k[0] == s) for s in (101, 202, 303)],
            round(median(v[3] for v in g.values()), 2),
        )
    print(
        "Success with extra final distance limit of 10 mm",
        {m: sum(v[2] and v[3] <= 10 for v in g.values()) for m, g in data.items()},
    )
    for name in [s for s in order if "fix_" + s in order]:
        g, h = data[name], data["fix_" + name]
        d = {k: h[k][2] - g[k][2] for k in g}
        c = Counter(d.values())
        change = [sum(v for k, v in d.items() if k[0] == s) for s in (101, 202, 303)]
        print(name, "gains", c[1], "losses", c[-1], "net by seed", change)
        if name == "5":
            print("Primary rule passed:", sum(change) >= 9.6 and min(change) > 0)


if __name__ == "__main__":
    other = "--ablation" in sys.argv
    path = "without_clock.csv" if other else "trials.csv"
    order = PRIMARY
    if "--large" in sys.argv:
        assert not other
        order = LARGE
        path = "magnitude.csv"
    folder = Path("no_clock" if other else ".")
    if "--collect" in sys.argv:
        with open(path, "w") as f:
            f.write("mode,seed,scene,lift,carry,place,mm\n")
            for s in [101, 202, 303]:
                for mode in order:
                    f.write((folder / f"{mode}_{s}.csv").read_text())
    summarize(path, order)
