"""Recount episode-level absolute errors and validate the matched design using only Python."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(name):
    with name.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(base):
    sources = json.loads((HERE / "sources.json").read_text())
    checks = {}
    for r in read(base / "checks.csv"):
        key = (r["dataset"], int(r["fold"]), r["scale"])
        assert key not in checks
        checks[key] = r
    channels = {}
    for r in read(HERE / "ranges.csv"):
        key = (r["dataset"], int(r["fold"]), r["feature"], int(r["channel"]))
        assert key not in channels
        channels[key] = r
    assert len(channels) == 60 * len(sources)
    coverage = {(r["dataset"], int(r["fold"])): r for r in read(HERE / "coverage.csv")}
    assert len(coverage) == 5 * len(sources)
    errors = defaultdict(list)
    seen = set()
    for r in read(base / "errors.csv"):
        k, f, scale, seed, i = (
            r["dataset"],
            int(r["fold"]),
            r["scale"],
            int(r["seed"]),
            int(r["episode"]),
        )
        n = sources[k]["total_episodes"]
        assert 0 <= i < n and f == i // (n // 5) and seed in range(31, 36)
        assert scale in ["minmax", "zscore"] and (k, f, scale, seed, i) not in seen
        seen.add((k, f, scale, seed, i))
        a, b = float(r["mae_train"]), float(r["mae_full"])
        assert math.isfinite(a) and math.isfinite(b) and a >= 0 and b >= 0
        errors[k, f, scale, seed].append((a, b))
    assert len(seen) == sum(x["total_episodes"] for x in sources.values()) * 10
    assert len(checks) == 10 * len(sources)
    rows = []
    for k, ds in sources.items():
        n = ds["total_episodes"] // 5
        for scale in ["minmax", "zscore"]:
            saved = []
            for f in range(5):
                r = checks[k, f, scale]
                assert int(r["test_episodes"]) == n
                assert (
                    int(r["train_frames"]) + int(r["test_frames"]) == ds["total_frames"]
                )
                assert float(r["max_ols_prediction_change"]) < 1e-8
                assert all(
                    0 < float(r["narrowest_" + v + "_ratio"]) <= 1
                    for v in ("state", "action")
                )
                assert all(
                    0 <= int(r[v + "_ranges_extended"]) <= 6
                    for v in ("state", "action")
                )
                for v in ("state", "action"):
                    entries = [channels[k, f, v, j] for j in range(6)]
                    assert all(
                        e["extended"] in {"0", "1"}
                        and 0 < float(e["training_to_full_width"]) <= 1
                        for e in entries
                    )
                    assert all(
                        int(e["extended"])
                        <= int(e["holdout_frames_beyond_training_limits"])
                        <= int(r["test_frames"])
                        for e in entries
                    )
                    assert sum(int(e["extended"]) for e in entries) == int(
                        r[v + "_ranges_extended"]
                    )
                    assert math.isclose(
                        min(float(e["training_to_full_width"]) for e in entries),
                        float(r["narrowest_" + v + "_ratio"]),
                        rel_tol=1e-10,
                    )
                assert all(
                    math.isfinite(float(r[v])) and float(r[v]) >= 0
                    for v in ("copy_mae", "ols_mae", "max_ols_prediction_change")
                )
                mass = coverage[k, f]
                n_frames = int(r["test_frames"])
                assert n_frames == int(mass["holdout_frames"])
                state, action, union = [
                    int(mass["beyond_" + col]) for col in ("state", "action", "either")
                ]
                assert max(state, action) <= union <= min(state + action, n_frames)
                for v in ("state", "action"):
                    deficits = [
                        int(
                            channels[k, f, v, j][
                                "holdout_frames_beyond_training_limits"
                            ]
                        )
                        for j in range(6)
                    ]
                    assert max(deficits) <= int(mass["beyond_" + v]) <= sum(deficits)
                byseed = []
                for seed in range(31, 36):
                    e = errors[k, f, scale, seed]
                    assert len(e) == n
                    byseed.append((mean(a for a, b in e), mean(b for a, b in e)))
                saved.append(byseed)
            assert (
                sum(int(checks[k, f, scale]["test_frames"]) for f in range(5))
                == ds["total_frames"]
            )
            for scope, folds in [("last_fifth", [4]), ("all_fifths", list(range(5)))]:
                per_seed = [
                    (
                        mean(saved[f][i][0] for f in folds),
                        mean(saved[f][i][1] for f in folds),
                    )
                    for i in range(5)
                ]
                gaps = [b - a for a, b in per_seed]
                t = mean(a for a, b in per_seed)
                z = mean(b for a, b in per_seed)
                rows.append(
                    dict(
                        dataset=k,
                        scope=scope,
                        scale=scale,
                        episodes=n * len(folds),
                        train_only_mae=t,
                        full_mae=z,
                        change=z - t,
                        percent=100 * (z - t) / t,
                        seed_min_change=min(gaps),
                        seed_max_change=max(gaps),
                        seeds_better=sum(g < 0 for g in gaps),
                        seeds_tied=sum(g == 0 for g in gaps),
                        groups_better=sum(
                            mean(b - a for a, b in saved[f]) < 0 for f in folds
                        ),
                        copy_mae=mean(
                            float(checks[k, f, scale]["copy_mae"]) for f in folds
                        ),
                        ols_mae=mean(
                            float(checks[k, f, scale]["ols_mae"]) for f in folds
                        ),
                        max_ols_prediction_change=max(
                            float(checks[k, f, scale]["max_ols_prediction_change"])
                            for f in folds
                        ),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=HERE)
    p.add_argument(
        "--write", action="store_true", help="Recreate summary.csv for a new run"
    )
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows = summarize(args.directory)
    path = args.directory / "summary.csv"
    if args.write:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    saved = read(path)
    assert len(rows) == len(saved)
    for v, w in zip(saved, rows):
        for k, x in w.items():
            if isinstance(x, float):
                assert math.isclose(x, float(v[k]), abs_tol=1e-10, rel_tol=1e-10)
            else:
                assert str(x) == v[k]
        print(
            "{dataset:6} {scope:11} {scale:6} train-only {train_only_mae:.5f}, full {full_mae:.5f}, relative change {percent:+.3f}%".format(
                **w
            )
        )
    print(
        "Checked the paired errors across 4 datasets, 5 folds, 5 seeds and 2 scaling methods."
    )


if __name__ == "__main__":
    main()
