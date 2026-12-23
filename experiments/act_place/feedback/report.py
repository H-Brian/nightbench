"""Validate matched trials and report counts using only the Python standard library."""

import csv
import sys
from pathlib import Path
from statistics import median

folder = Path("feedback")
modes = ["0", "mix", "fix_mix", "5", "fix_5", "12", "fix_12"]
cases = [(k, m) for k in ("both", "history") for m in modes] + [
    ("vision", "0"),
    ("frozen", "0"),
    ("static", "0"),
]
fresh = [(k, "0") for k in ("clock", "joints", "both", "history", "vision")]
seeds = [101, 202, 303]
fields = [
    "sensors",
    "mode",
    "seed",
    "scene",
    "lift",
    "carry",
    "place",
    "mm",
    "visible",
    "final_grip",
    "final_open",
]


def collect(dest, items, prefix=""):
    rows = []
    for k, m in items:
        for seed in seeds:
            with (folder / f"{prefix}{k}.{m}_{seed}.csv").open() as f:
                block = list(csv.reader(f))
            assert len(block) == 32 and all(
                r[:3] == [k, m, str(seed)] and len(r) == len(fields) for r in block
            )
            rows.extend(block)
    with (folder / dest).open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def read(path, base=7000):
    with Path(path).open() as f:
        data = {}
        for r in csv.DictReader(f):
            key = (r.get("sensors", "base"), r["mode"])
            scene = int(r["scene"])
            seed = int(r["seed"])
            start = base + 100 * seeds.index(seed)
            assert start <= scene < start + 32 and scene not in data.setdefault(key, {})
            event = tuple(int(r[c]) for c in ["lift", "carry", "place"])
            assert set(event) <= {0, 1} and (
                not event[2] or (all(event) and float(r["mm"]) <= 30.0001)
            )
            if "visible" in r:
                assert 0 <= int(r["visible"]) <= 40
                assert int(r["final_open"]) in (0, 1) and int(r["final_grip"]) in (0, 1)
                assert not event[2] or (
                    int(r["final_open"]) and not int(r["final_grip"])
                )
            data[key][scene] = r
    for d in data.values():
        assert len(d) == 96
    return data


def hits(g, k="place"):
    return {i for i, r in g.items() if int(r[k])}


def paired(a, b):
    print("gained", len(hits(b) - hits(a)), "lost", len(hits(a) - hits(b)))


def summarize(groups):
    print(
        "inputs timing | lifts carries placements | placements/seed | median mm | failures >30mm | final grip | open"
    )
    for key, g in groups.items():
        assert g.keys() == groups["joints", "0"].keys()
        won = hits(g)
        counts = [sum(int(g[i]["seed"]) == s for i in won) for s in seeds]
        far = sum(float(r["mm"]) > 30 for i, r in g.items() if i not in won)
        print(
            *key,
            *[len(hits(g, c)) for c in fields[4:7]],
            counts,
            round(median(float(r["mm"]) for r in g.values()), 2),
            far,
            *(
                [len(hits(g, k)) for k in ["final_grip", "final_open"]]
                if "final_grip" in next(iter(g.values()))
                else []
            ),
        )
        if key == ("both", "0"):
            print("combined criterion:", len(won) >= 80 and min(counts) >= 24)
    print("history to both", end=" ")
    paired(groups["history", "0"], groups["both", "0"])


def main():
    if "--collect" in sys.argv:
        collect("results.csv", cases)
        collect("fresh.csv", fresh, "fresh_")
    groups = read(folder / "results.csv")
    assert set(groups) == set(cases)
    groups["joints", "0"] = read("without_clock.csv")["base", "0"]
    groups["clock", "0"] = read("trials.csv")["base", "0"]
    summarize(groups)
    for kind in ("both", "history"):
        for m in ["5", "12", "mix"]:
            print(kind, m, end=" ")
            paired(groups[kind, m], groups[kind, "fix_" + m])
    print("New starts with fixed weights")
    new = read(folder / "fresh.csv", 8000)
    assert set(new) == set(fresh)
    assert set(new["both", "0"]).isdisjoint(groups["both", "0"])
    summarize(new)


if __name__ == "__main__":
    main()
