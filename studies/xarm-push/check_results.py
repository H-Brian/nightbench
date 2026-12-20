"""Recount the published simulator outcomes using only the Python standard library."""

import csv
import json
import sys
from pathlib import Path


def check(folder):
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "outcomes.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {
        (seed, start) for seed in range(31, 39) for start in range(10100, 10200)
    }
    keys = {(int(row["fit"]), int(row["layout"])) for row in rows}
    if keys != expected or len(rows) != len(keys):
        raise ValueError("Expected one paired result for each fit and layout")
    print("Training pool       Target reached   In range at end")
    for name, metric in summary["sim"].items():
        wins = [int(r[name + "_success"]) for r in rows]
        end = [int(r[name + "_end_success"]) for r in rows]
        if not all(0 <= y <= x <= 1 for x, y in zip(wins, end)):
            raise ValueError(f"Invalid result for {name}")
        by_fit = [
            sum(x for x, r in zip(wins, rows) if int(r["fit"]) == s)
            for s in range(31, 39)
        ]
        if (sum(wins), sum(end), by_fit) != (
            metric["hits"],
            metric["end_hits"],
            metric["hits_by_fit"],
        ):
            raise ValueError(f"Totals disagree for {name}")
        if name != "once":
            ref = [int(r["once_success"]) for r in rows]
            gains = sum(x > y for x, y in zip(wins, ref))
            losses = sum(x < y for x, y in zip(wins, ref))
            if (gains, losses) != (metric["gains"], metric["losses"]):
                raise ValueError(f"Paired changes disagree for {name}")
        print(
            f"{name:18s}  {sum(wins):3d} / {len(wins)}          {sum(end):3d} / {len(end)}"
        )
    print(
        f"Verified {len(rows) * len(summary['sim']):,} outcomes across {len(rows)} matched cases."
    )


if __name__ == "__main__":
    check(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "results"
    )
