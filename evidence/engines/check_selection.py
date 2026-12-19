"""Verify selection, matched fitted layers, and policy outcomes. Standard library."""

from pathlib import Path
from statistics import mean
import argparse
import csv
import hashlib
import json
import math
import random

SEEDS = (73, 74, 75)
ARMS = ("all", "top", "random", "close", "matched")
GEOMETRY = ("yaw", "goal_x", "goal_y", "finger_x", "finger_y")


def xyz(row):
    return tuple(float(row[k]) for k in GEOMETRY)


def read(filename):
    with filename.open() as stream:
        return list(csv.DictReader(stream))


def recount(folder):
    demos = read(folder / "demonstrations.csv")
    assert [int(r["layout"]) for r in demos] == list(range(640))
    geometry = {xyz(r) for r in demos}
    assert len(geometry) == 640
    assert all(
        abs(math.hypot(*xyz(r)[1:3]) - float(r["goal_distance"])) < 1e-12 for r in demos
    )
    selected = {
        a: sorted(range(640), key=lambda i: float(demos[i][label]))[:160]
        for a, label in [("top", "final_distance"), ("close", "goal_distance")]
    }
    fits = {}
    pooled = {}
    for seed in SEEDS:
        features = []
        for arm in ARMS:
            b = (folder / f"{arm}-{seed}.json").read_bytes()
            model = json.loads(b)
            assert model["arm"] == arm and model["seed"] == seed
            ids = model["episodes"]
            assert len(ids) == len(set(ids)) == (640 if arm == "all" else 160)
            assert set(ids).issubset(range(640))
            if arm in selected:
                assert ids == selected[arm]
            if arm == "matched":
                order = sorted(
                    range(640), key=lambda i: float(demos[i]["goal_distance"])
                )
                for j in range(0, 640, 40):
                    bucket = set(order[j : j + 40])
                    assert len(bucket.intersection(ids)) == len(
                        bucket.intersection(selected["top"])
                    )
            features.append(model["w"])
            fits[arm, seed] = hashlib.sha256(b).hexdigest()
            pooled.setdefault(arm, []).extend(
                float(demos[i]["goal_distance"]) for i in ids
            )
        assert all(w == features[0] for w in features)
    outcomes = {}
    initial = {}
    rows = read(folder / "outcomes.csv")
    assert len(rows) == 3840
    for r in rows:
        arm, seed, layout = r["arm"], int(r["seed"]), int(r["layout"])
        start = xyz(r)
        assert r["fit_id"] == fits[arm, seed] and 0 <= layout < 256
        assert start == initial.setdefault(layout, start) and start not in geometry
        dist = math.hypot(
            float(r["final_x"]) - start[1], float(r["final_y"]) - start[2]
        )
        assert abs(dist - float(r["distance"])) < 1e-12 and int(r["hit"]) == int(
            dist <= 0.02
        )
        assert (arm, seed, layout) not in outcomes
        outcomes[arm, seed, layout] = int(r["hit"])
    assert len(initial) == len(set(initial.values())) == 256
    table = {}
    for arm in ARMS:
        counts = [sum(outcomes[arm, z, i] for i in range(256)) for z in SEEDS]
        margins = [
            sum(outcomes[arm, z, i] - outcomes["all", z, i] for z in SEEDS)
            for i in range(256)
        ]
        table[arm] = dict(
            hits=counts,
            total_hits=sum(counts),
            percent=100 * sum(counts) / 768,
            difference_vs_all_pp=100 * sum(margins) / 768,
            avg_train_start_mm=1000 * mean(pooled[arm]),
        )
        if arm == "top":
            rng = random.Random(20261219)
            d = sorted(
                sum(rng.choices(margins, k=256)) * 100 / 768 for _ in range(10000)
            )
            table[arm]["paired_layout_interval_pp"] = [d[249], d[9749]]
    margin = [
        sum(outcomes["top", z, i] - outcomes["matched", z, i] for z in SEEDS)
        for i in range(256)
    ]
    rng = random.Random(20261219)
    d = sorted(sum(rng.choices(margin, k=256)) * 100 / 768 for _ in range(10000))
    table["top_minus_matched_pp"] = 100 * sum(margin) / 768
    table["top_minus_matched_interval_pp"] = [d[249], d[9749]]
    table["top_and_close_overlap"] = len(set(selected["top"]) & set(selected["close"]))
    return table


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep assertions enabled.")
    p = argparse.ArgumentParser()
    p.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "selection",
    )
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = recount(args.folder)
    path = args.folder / "counts.json"
    if args.write:
        path.write_text(json.dumps(report, indent=2) + "\n")
    elif path.exists():
        assert json.loads(path.read_text()) == report
        print("Counts agree with saved selection summary.")
    print(json.dumps(report, indent=2))
