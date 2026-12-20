"""Check all 48 matched sets, summarize by episode and optionally refresh the report."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
JOINTS = [f"joint_{i}_change" for i in range(6, 12)]
METRICS = [
    "input_change",
    "first_change",
    "plan_change",
    "first_error",
    "plan_error",
    *JOINTS,
]
STEP = 0.08791351318359375


def load(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        keys = ["episode", "frame", "condition", "index", "offset", *METRICS]
        if reader.fieldnames != keys:
            raise ValueError("Invalid columns")
        return [
            {
                k: (
                    v
                    if k == "condition"
                    else int(v)
                    if k in {"episode", "frame", "index"}
                    else float(v)
                )
                for k, v in row.items()
            }
            for row in reader
        ]


def validate(rows):
    expected = Counter([("clean", -1, 0.0), ("repeat", -1, 0.0), ("observed", 3, STEP)])
    expected.update(
        (tag, idx, sign * d)
        for tag, d in [("small", 0.001), ("step", STEP)]
        for idx in (2, 4, 10)
        for sign in (-1, 1)
    )
    groups = defaultdict(list)
    for r in rows:
        if r["frame"] < 0 or any(not isfinite(r[k]) or r[k] < 0 for k in METRICS):
            raise ValueError("Bad frame or metric")
        if not isclose(
            fmean(r[k] for k in JOINTS), r["first_change"], rel_tol=1e-5, abs_tol=1e-9
        ):
            raise ValueError("First command disagrees with per-joint values")
        groups[r["episode"], r["frame"]].append(r)
    if Counter(ep for ep, _ in groups) != Counter({ep: 3 for ep in range(16)}):
        raise ValueError("Expected three scenes for each episode 0 through 15")
    for key, g in groups.items():
        labels = Counter(
            (
                r["condition"],
                r["index"],
                abs(r["offset"]) if r["condition"] == "observed" else r["offset"],
            )
            for r in g
        )
        if labels != expected:
            raise ValueError(f"Missing or duplicate variants at {key}")
        clean, repeat = [
            next(r for r in g if r["condition"] == c) for c in ["clean", "repeat"]
        ]
        if any(
            clean[f] != 0 for f in ["input_change", "first_change", "plan_change"]
        ) or any(abs(clean[f] - repeat[f]) > 1e-5 for f in METRICS):
            raise ValueError(f"Invalid baseline or repeat at {key}")


def summarize(rows):
    validate(rows)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = r["condition"] + (
            f"_{r['index']}" if r["condition"] in ("small", "step") else ""
        )
        groups[key][r["episode"]].append(r)
    means = {
        key: [{f: fmean(r[f] for r in group[i]) for f in METRICS} for i in range(16)]
        for key, group in groups.items()
    }
    result = {}
    for key, average in means.items():
        entry = {f: median(x[f] for x in average) for f in METRICS}
        for f in ["first_error", "plan_error"]:
            delta = [x[f] - base[f] for x, base in zip(average, means["clean"])]
            entry[f + "_paired_delta"] = median(delta)
            entry[f + "_higher_episodes"] = sum(d > 0 for d in delta)
        entry["first_change_range"] = [
            func(x["first_change"] for x in average) for func in (min, max)
        ]
        result[key] = entry
    return result


def embed(page, rows):
    validate(rows)
    data = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    src = page.read_text()
    src, n = re.subn(
        r"(?m)^const records=(?:__ROWS__|\[.*\]);$",
        lambda m: f"const records={data};",
        src,
    )
    if n != 1:
        raise ValueError("Unexpected HTML")
    page.write_text(src)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, nargs="?", default=HERE / "replay.csv")
    p.add_argument(
        "--embed",
        metavar="HTML",
        type=Path,
        help="Refresh an existing copy of Nightbench-Replay.html in place",
    )
    args = p.parse_args()
    rows = load(args.csv)
    out = summarize(rows)
    if args.embed:
        embed(args.embed, rows)
    print(json.dumps(out, indent=2, allow_nan=False))
