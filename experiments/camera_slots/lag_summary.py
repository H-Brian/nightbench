"""Recount summaries for a single advanced image. No inference dependencies."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from recorded_summary import check_recorded
from recount import read


def check_lag(rows, saved):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check_recorded(saved)
    assert len(rows) == len(saved)
    for row, old in zip(rows, saved, strict=True):
        assert all(row[k] == old[k] for k in ("episode", "frame", "seed"))
        assert row["top_frame"] == old["frame"] + 1
        assert row["reference"] == old["agreement"]["reference"]
        t = row["shift"]
        assert len(t["peak"]) == len(t["first"]) == 6
        assert all(0 <= a <= b < math.inf for a, b in zip(t["first"], t["peak"]))
        for group, indices in (("arm", range(5)), ("gripper", [5])):
            a, b = row["reference"][group], row["advanced"][group]
            assert 0 <= b < math.inf
            assert abs(a - b) - 1e-10 <= t[group] <= a + b + 1e-10
            upper = mean(t["peak"][i] / old["scale"][i] for i in indices)
            assert max(0, upper / 50 - 1e-10) <= t[group] <= upper + 1e-10

    out = {"windows": len(rows)}
    for group in ("arm", "gripper"):
        shifts = [r["shift"][group] for r in rows]
        redraws = [r["tests"]["redraw"][group] for r in saved]
        deltas = [r["advanced"][group] - r["reference"][group] for r in rows]
        out[group] = {
            "mean_shift": mean(shifts),
            "mean_redraw_shift": mean(redraws),
            "mean_reference_error": mean(r["reference"][group] for r in rows),
            "mean_advanced_error": mean(r["advanced"][group] for r in rows),
            "mean_redraw_error": mean(r["agreement"]["redraw"][group] for r in saved),
            "changed_windows": sum(s > 0 for s in shifts),
            "larger_than_redraw": sum(x > y for x, y in zip(shifts, redraws)),
            "higher_error": sum(d > 0 for d in deltas),
            "lower_error": sum(d < 0 for d in deltas),
            "error_change_by_episode": {
                ep: mean(d for r, d in zip(rows, deltas) if r["episode"] == ep)
                for ep in sorted({r["episode"] for r in rows})
            },
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("evidence") / "lag.jsonl",
    )
    p.add_argument(
        "--saved",
        type=Path,
        default=Path(__file__).with_name("evidence") / "recorded.jsonl",
    )
    args = p.parse_args()
    print(json.dumps(check_lag(read(args.path), read(args.saved)), indent=2))
