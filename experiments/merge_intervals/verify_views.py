"""Test each view independently where the dataset reader normally stops at the first error."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from alignment import ranges, rows
from real import VIEWS, get, validate


def alone(path):
    d = get(path, "torchcodec")
    result = {}
    for k in VIEWS:
        status = defaultdict(list)
        for row in sorted(
            rows(path, "data", ["index", "timestamp", "episode_index"]),
            key=lambda r: r["index"],
        ):
            try:
                d.reader._query_videos({k: [row["timestamp"]]}, row["episode_index"])[k]
            except Exception as err:
                status[type(err).__name__].append(row["index"])
            else:
                status["returned"].append(row["index"])
        result[k] = {s: ranges(ids) for s, ids in status.items()}
    return result


def rotate(w):
    n = 2668
    source = get(w / "release/recorded_split", "torchcodec")
    opposite = get(w / "release/recorded_reverse_split", "torchcodec")
    assert len(source) == len(opposite) == n
    for i in range(n):
        a = source[(i + 241) % n]
        b = opposite[i]
        assert i == b["index"].item() and all(
            b[k].equal(a[k]) for k in ["action", *VIEWS]
        )
    return n


if __name__ == "__main__":
    w, d = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    validate(w / "raw")
    z = {}
    for k in ["missing", "release/recorded"]:
        z[k] = alone(w / k)
        print(k, z[k], flush=True)
    z["reverse_split_equal_after_rotation"] = rotate(w)
    with (d / "views.json").open("x") as f:
        json.dump(z, f, indent=2)
