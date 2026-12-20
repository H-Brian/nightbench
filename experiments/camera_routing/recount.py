"""Recount paired camera-order tests from saved measurements. No inference."""
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
HORIZONS = (1, 5, 10, 25, 50)
GUARD = 0.00001


def check(condition, why):
    if not condition:
        raise ValueError(why)


def choose(a, b):
    """Lower error wins only if the two ranges separate by more than GUARD."""
    check(all(math.isfinite(x) and x >= 0 for x in a + b) and a and b, "bad error")
    if max(a) + GUARD < min(b):
        return "keep"
    if max(b) + GUARD < min(a):
        return "reverse"
    return "abstain"


def replay(rows):
    episodes = [i for i in range(25) if i % 6]
    flips = set(random.Random(8129).sample(episodes, 10))
    runs, frames = defaultdict(dict), {}
    counts = {"act": 1, "smolvla": 2}
    for row in rows:
        m = row["model"]
        e, f, h, d = (int(row[k]) for k in ("episode", "frame", "horizon", "draw"))
        check(int(row["flipped"]) == int(e in flips), "incorrect reversal label")
        check(f >= 0 and frames.setdefault(e, f) == f, "mismatched frame")
        check(m in counts and d in range(counts[m]), "unexpected model or draw")
        check(d not in runs[m, h, e], "duplicate row")
        runs[m, h, e][d] = tuple(float(row[k]) for k in ("keep", "reverse"))
    expected = {(m, h, e) for m in counts for h in HORIZONS for e in episodes}
    check(set(runs) == expected, "missing or extra scenes")
    result = {}
    for m in counts:
        for h in HORIZONS:
            tally = Counter(correct=0, wrong=0, abstain=0, reversals_found=0)
            ratios = []
            for e in episodes:
                group = runs[m, h, e]
                check(len(group) == counts[m], "incomplete draws")
                keep, reverse = zip(*group.values())
                decision = choose(keep, reverse)
                truth = "reverse" if e in flips else "keep"
                if decision == "abstain":
                    tally["abstain"] += 1
                elif decision == truth:
                    tally["correct"] += 1
                    tally["reversals_found"] += int(e in flips)
                else:
                    tally["wrong"] += 1
                original, swapped = (reverse, keep) if e in flips else (keep, reverse)
                check(mean(original) > 0, "undefined ratio")
                ratios.append(mean(swapped) / mean(original))
            result[f"{m}_{h}"] = dict(tally, median_ratio=median(ratios))
    return result


def simulation(pairs):
    check([p["seed"] for p in pairs] == list(range(5)), "unexpected seeds")
    metrics = defaultdict(list)
    for p in pairs:
        check(p["same_initial_views_and_state"] and p["control_hold_steps"] >= 10,
              "reset or replay control failed")
        for h in ("1", "50"):
            errors = p["expert_comparison"][h]
            vote = choose([errors["original"]], [errors["swap"]])
            metrics["closer_" + h].append((vote == "keep", vote == "reverse"))
        routes = (p["original"], p["swap"])
        for r in routes:
            check(r["steps"] == 600 and math.isfinite(r["max_height"]), "bad rollout")
            check(r["success"] == (r["grasped"] and r["max_height"] >= .03), "bad lift")
            check(r["held_200ms"] == (r["longest_hold_steps"] >= 10), "bad hold")
            check((r["first_lift_step"] is not None) ==
                  (r["max_height_while_grasped"] >= .03), "bad simultaneous lift")
        for key in ("grasped", "success", "held_200ms"):
            metrics[key].append(tuple(r[key] for r in routes))
    return {k: dict(original=sum(a for a, b in v), swapped=sum(b for a, b in v),
                    both=v.count((True, True)), neither=v.count((False, False)))
            for k, v in metrics.items()}


def recount():
    with (ROOT / "eraser.csv").open(newline="") as f:
        result = replay(csv.DictReader(f))
    return {"replay": result, "simulation": simulation(json.loads((ROOT / "cube.json").read_text()))}


if __name__ == "__main__":
    print(json.dumps(recount(), indent=2))
