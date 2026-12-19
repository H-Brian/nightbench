"""Recount recorded outcomes locally. Uses the standard library only."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import median

N = 256
SCENARIOS = {
    "primary": (73, 240),
    "half_step": (73, 480),
    "seed74": (74, 240),
    "seed75": (75, 240),
    "reference": (None, 240),
    "no_motion": (None, 240),
    "slab": (73, 240),
    "quarter_step": (73, 960),
}


def bootstrap(changes):
    """Two-sided percentile interval, 10,000 draws of entire matched layouts."""
    rng = random.Random(20261219)
    draws = sorted(sum(rng.choices(changes, k=N)) * 100 / N for _ in range(10000))
    return [draws[249], draws[9749]]


def recount(folder):
    with (folder / "outcomes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(SCENARIOS) * 2 * N
    index = {}
    starts = {}
    for r in rows:
        name = r["scenario"]
        seed, hz = SCENARIOS[name]
        i = int(r["layout"])
        e = r["engine"]
        assert (name, e, i) not in index
        assert int(r["hz"]) == hz
        if seed:
            model = (folder / f"fit-{seed}.json").read_bytes()
            assert hashlib.sha256(model).hexdigest() == r["fit_id"]
            assert json.loads(model)["seed"] == seed
        else:
            assert r["fit_id"] == "none"
        s = [float(r[k]) for k in ("yaw", "goal_x", "goal_y", "finger_x", "finger_y")]
        assert starts.setdefault(i, s) == s
        assert 0.08 <= math.hypot(*s[1:3]) <= 0.225
        x, y = float(r["final_x"]), float(r["final_y"])
        dist = math.hypot(x - s[1], y - s[2])
        assert abs(dist - float(r["distance"])) < 1e-12
        assert int(r["hit"]) == int(dist <= 0.02)
        if name == "no_motion":
            assert math.hypot(x, y) < 0.001 and not int(r["hit"])
        index[name, e, i] = r
    summary = {}
    for name in SCENARIOS:
        pairs = [(index[name, "MuJoCo", i], index[name, "Bullet", i]) for i in range(N)]
        discrepancy = []
        for a, b in pairs:
            assert a["first_vx"] == b["first_vx"] and a["first_vy"] == b["first_vy"]
            discrepancy.append(
                math.hypot(
                    float(a["final_x"]) - float(b["final_x"]),
                    float(a["final_y"]) - float(b["final_y"]),
                )
                * 1000
            )

        def tab(mm):
            successes = [
                (
                    int(float(a["distance"]) <= mm / 1000),
                    int(float(b["distance"]) <= mm / 1000),
                )
                for a, b in pairs
            ]
            changes = [y - x for x, y in successes]
            return dict(
                mujoco=sum(x for x, y in successes),
                bullet=sum(y for x, y in successes),
                mujoco_only=changes.count(-1),
                bullet_only=changes.count(1),
                both=successes.count((1, 1)),
                neither=successes.count((0, 0)),
                bullet_minus_mujoco_pp=100 * sum(changes) / N,
                flip_pct=100 * sum(map(abs, changes)) / N,
            )

        s = tab(20)
        s.update(
            n_layouts=N,
            mujoco_low_z=sum(float(a["final_z"]) < 0.019 for a, b in pairs),
            bullet_low_z=sum(float(b["final_z"]) < 0.019 for a, b in pairs),
            mujoco_min_z_mm=1000 * min(float(a["final_z"]) for a, b in pairs),
            bullet_min_z_mm=1000 * min(float(b["final_z"]) for a, b in pairs),
            median_gap_mm=median(discrepancy),
            mean_gap_mm=math.fsum(discrepancy) / N,
            at_10_mm=tab(10),
            at_30_mm=tab(30),
        )
        if name in ("primary", "half_step", "quarter_step", "slab"):
            s["paired_bootstrap_95_pp"] = bootstrap(
                [int(b["hit"]) - int(a["hit"]) for a, b in pairs]
            )
        summary[name] = s
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    p = argparse.ArgumentParser()
    p.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = recount(args.folder)
    path = args.folder / "counts.json"
    if args.write:
        path.write_text(json.dumps(report, indent=2) + "\n")
    elif path.exists():
        assert json.loads(path.read_text()) == report
        print("Counts agree with saved summary.")
    print(
        "Case         MuJoCo  Bullet  B-M points   M only  B only   Flips     Median gap"
    )
    for case, s in report.items():
        print(
            f"{case:12s} {s['mujoco']:6d} {s['bullet']:6d}  {s['bullet_minus_mujoco_pp']:+8.2f}    {s['mujoco_only']:5d}   {s['bullet_only']:5d}   {s['flip_pct']:5.1f}%     {s['median_gap_mm']:5.1f} mm"
        )
    print(
        "Primary paired 95% interval in percentage points",
        report["primary"]["paired_bootstrap_95_pp"],
    )
