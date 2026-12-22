"""Recount the camera choices from saved margins with Python alone."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def margins(g):
    if len(g) != 21:
        raise ValueError("Expected 21 samples over four seconds")
    return {
        "last": g[-1],
        "two": max(g[0], g[-1]),
        "any": max(g),
        "three": max(min(g[j:j+3]) for j in range(19)),
    }


def counts(rows):
    result = {}
    for r in rows:
        for label, value in margins(r["grid"]).items():
            record = result.setdefault(label, {"alarms": [], "failures": [], "unknown": []})
            if value == 0:
                record["unknown"].append(r["idx"])
            if value < 0:
                record["alarms" if r["y"] else "failures"].append(r["idx"])
    return result


def load():
    return json.loads((ROOT / "results" / "timing.json").read_text())["rows"]


if __name__ == "__main__":
    for name, scores in counts(load()).items():
        print(name, "successes flagged", len(scores["alarms"]), "failures flagged",
              len(scores["failures"]), "unresolved", len(scores["unknown"]))
