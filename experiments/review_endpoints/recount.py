"""Recount derived results without a network connection, a model or third-party packages."""

import csv
import json
from pathlib import Path

TASKS = ("marker", "nut")
ARMS = ("ordinary", "checklist", "definition", "definition_later")
SAVED = Path(__file__).with_name("attempts.csv")


def load():
    with SAVED.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(task, i) for task in TASKS for i in range(50)}
    if len(rows) != len(expected) or {(r["task"], int(r["split"])) for r in rows} != expected:
        raise ValueError("Need 50 distinct episodes per split")
    if len({(r["task"], int(r["source"])) for r in rows}) != len(rows):
        raise ValueError("Duplicate source attempt")
    for row in rows:
        if row["outcome"] not in ("success", "failure", "timeout"):
            raise ValueError("Unknown outcome")
        a, b = int(row["policy_steps"]), int(row["valid_steps"])
        if not 1 <= a <= b <= int(row["stored_steps"]):
            raise ValueError("Inconsistent endpoint lengths")
        if {row["policy_flag"], row["valid_flag"]} - {"0", "1"}:
            raise ValueError("Expected binary flags")
        if a == b and row["policy_flag"] != row["valid_flag"]:
            raise ValueError("Identical endpoints must give the same gripper flag")
    return rows


def sessions(row, arm):
    votes = row[arm].split()
    width = 3 if arm == "checklist" else 1
    if len(votes) != 3 or any(len(v) != width or set(v) - set("YyNn") for v in votes):
        raise ValueError(f"Invalid votes for {arm}")
    return [v.upper() == "Y" * width for v in votes]


def majority(row, arm):
    return sum(sessions(row, arm)) >= 2


def tally(rows, arm):
    truth = [r["outcome"] == "success" for r in rows]
    labels = [majority(r, arm) for r in rows]
    return {
        "matches": sum(a == b for a, b in zip(labels, truth)),
        "false_passes": sum(a and not b for a, b in zip(labels, truth)),
        "missed_successes": sum(b and not a for a, b in zip(labels, truth)),
        "session_matches": [
            sum(sessions(r, arm)[i] == b for r, b in zip(rows, truth)) for i in range(3)
        ],
    }


def report(rows):
    signals = {}
    for task in TASKS:
        trials = [r for r in rows if r["task"] == task]
        signals[task] = {
            "attempts": len(trials),
            "reopen_by_task_stop": sum(int(r["policy_flag"]) for r in trials),
            "reopen_by_valid_end": sum(int(r["valid_flag"]) for r in trials),
            "longer_valid": sum(r["valid_steps"] != r["policy_steps"] for r in trials),
            "changed_flags": [
                int(r["split"]) for r in trials if r["policy_flag"] != r["valid_flag"]
            ],
        }
    explicit = [r for r in rows if r["outcome"] != "timeout"]
    return {
        "gripper": signals,
        "timeouts_excluded_from_visual_scoring": len(rows) - len(explicit),
        "visual_attempts": len(explicit),
        "recorded_successes": sum(r["outcome"] == "success" for r in explicit),
        "visual": {arm: tally(explicit, arm) for arm in ARMS},
        "checklist_switches": sum(
            majority(r, "ordinary") != majority(r, "checklist") for r in explicit
        ),
    }


if __name__ == "__main__":
    print(json.dumps(report(load()), indent=2))
