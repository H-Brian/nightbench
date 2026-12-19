"""Recompute accuracies from paired decisions with the Python standard library."""

import csv, json, sys, math
from pathlib import Path
from design import ASSIGNMENTS, MODELS, SEEDS, partitions, clips

if not __debug__:
    raise SystemExit("Run without Python optimization.")
y, lengths = clips()
screen = json.loads(Path("screen.json").read_text())
assert sum(lengths) == 25650 and screen == {
    "xarm_unique_encoded_images": 20000,
    "pusht_unique_encoded_images": 25613,
    "shared_encoded_images": 0,
    "distinct_clips": len(y),
    "selected_distinct_images": 9 * len(y),
    "label_totals": [sum(y), len(y)],
}
plan = json.loads(Path("assignments.json").read_text())
assert plan == {str(a): partitions(a) for a in ASSIGNMENTS}
records = {}
groups = {}
raw = {}
epochs = {}
with open("predictions.csv") as f:
    for r in csv.DictReader(f):
        a, seed, fold, i, label, seen, epoch = map(
            int,
            (
                r[k]
                for k in (
                    "assignment",
                    "seed",
                    "fold",
                    "clip",
                    "label",
                    "seen",
                    "chosen_epoch",
                )
            ),
        )
        m = r["model"]
        side = r["side"]
        assert m in MODELS and seed in SEEDS and a in ASSIGNMENTS and fold in range(10)
        assert (
            side in ("A", "B")
            and i in range(len(y))
            and label == y[i]
            and 1 <= epoch <= 30
        )
        g = plan[str(a)][fold]
        assert i in g["order"] and int(i in g[side]) == seen
        assert groups.setdefault((a, i), fold) == fold
        assert epochs.setdefault((a, m, seed, fold, side), epoch) == epoch
        key = (a, m, seed, i, seen)
        assert key not in records
        probs = [float(r[k]) for k in ("probability", "final_probability")]
        assert all(0 <= p <= 1 for p in probs)
        records[key] = [(p >= 0.5) == bool(label) for p in probs]
        raw[key] = probs
assert len(records) == 206 * 2 * 3 * 2 * 2 and len(epochs) == 2 * 2 * 3 * 10 * 2


def report(a, checkpoint, seeds=SEEDS, exclude=None):
    targets = [(s, i) for s in seeds for i in range(206) if groups[a, i] != exclude]
    n = len(targets)
    d = {"n": n, "always_negative": sum(not y[i] for _, i in targets)}
    scores = {}
    for m in MODELS:
        familiar = [records[a, m, s, i, 1][checkpoint] for s, i in targets]
        new = [records[a, m, s, i, 0][checkpoint] for s, i in targets]
        gain = sum(u and not v for u, v in zip(familiar, new))
        lost = sum(v and not u for u, v in zip(familiar, new))
        scores[m] = dict(
            familiar=sum(familiar),
            new=sum(new),
            gain=gain,
            lost=lost,
            familiar_accuracy=sum(familiar) / n,
            new_accuracy=sum(new) / n,
            advantage_points=100 * (gain - lost) / n,
        )
        for tag, seen, acc in [("familiar", 1, familiar), ("new", 0, new)]:
            by_label = [
                [hit for hit, (seed, i) in zip(acc, targets) if y[i] == k]
                for k in range(2)
            ]
            scores[m][tag + "_balanced_accuracy"] = (
                sum(sum(cl) / len(cl) for cl in by_label) / 2
            )
            scores[m][tag + "_brier"] = (
                math.fsum(
                    (raw[a, m, s, i, seen][checkpoint] - y[i]) ** 2 for s, i in targets
                )
                / n
            )
        d[m] = scores[m]
    d["familiar_difference"] = d["final"]["familiar"] - d["average"]["familiar"]
    d["new_difference"] = d["final"]["new"] - d["average"]["new"]
    d["xarm_direction"] = d["familiar_difference"] > 0 and d["new_difference"] < 0
    return d


def stats(a, checkpoint):
    full = report(a, checkpoint)
    seed = [report(a, checkpoint, (k,)) for k in SEEDS]
    omitted = [report(a, checkpoint, exclude=k) for k in range(10)]
    full["by_seed"] = seed
    full["seeds_xarm_direction"] = sum(z["xarm_direction"] for z in seed)
    full["omissions_xarm_direction"] = sum(z["xarm_direction"] for z in omitted)
    full["omit_one_ranges_points"] = {}
    for m in MODELS:
        gains = [z[m]["advantage_points"] for z in omitted]
        full["omit_one_ranges_points"][m] = [min(gains), max(gains)]
    for cond in ["familiar_difference", "new_difference"]:
        gaps = [100 * z[cond] / z["n"] for z in omitted]
        full["omit_one_ranges_points"][cond] = [min(gaps), max(gaps)]
    return full


results = {str(a): {"selected": stats(a, 0), "last": stats(a, 1)} for a in ASSIGNMENTS}
for a, modes in results.items():
    for mode, d in modes.items():
        print(
            a,
            mode,
            "final familiar/new",
            d["final"]["familiar"],
            d["final"]["new"],
            "average familiar/new",
            d["average"]["familiar"],
            d["average"]["new"],
            "of",
            d["n"],
            "xarm direction",
            d["xarm_direction"],
        )
if "--write" in sys.argv:
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
else:
    assert json.loads(Path("results.json").read_text()) == results
    print(
        "Validated",
        len(records),
        "scores per checkpoint,",
        len(epochs),
        "fits and all summary values.",
    )


def summary_table():
    yield [
        "assignment",
        "checkpoint",
        "model",
        "decisions",
        "familiar_correct",
        "new_correct",
        "familiar_accuracy",
        "new_accuracy",
        "gain_percentage_points",
        "wrong_to_right",
        "right_to_wrong",
        "familiar_balanced",
        "new_balanced",
        "familiar_brier",
        "new_brier",
    ]
    for assignment, checkpoints in results.items():
        for checkpoint, stats in checkpoints.items():
            for m in MODELS:
                r = stats[m]
                yield [
                    assignment,
                    checkpoint,
                    m,
                    stats["n"],
                    r["familiar"],
                    r["new"],
                    r["familiar_accuracy"],
                    r["new_accuracy"],
                    r["advantage_points"],
                    r["gain"],
                    r["lost"],
                    r["familiar_balanced_accuracy"],
                    r["new_balanced_accuracy"],
                    r["familiar_brier"],
                    r["new_brier"],
                ]


if "--write" in sys.argv:
    with open("summary.csv", "w", newline="") as out:
        csv.writer(out, lineterminator="\n").writerows(summary_table())
else:
    with open("summary.csv") as saved:
        assert list(csv.reader(saved)) == [
            list(map(str, row)) for row in summary_table()
        ]
