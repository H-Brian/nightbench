"""Extract initial cube distances from the exact SO-101 Nexus schema used here."""

import csv
import sys
import argparse
import json
import math
from pathlib import Path


def index_pair(info):
    spec = info["features"]["observation.environment_state"]
    names = spec["names"]
    if spec["shape"] != [31] or names[21:23] != ["object_pose_0", "object_pose_1"]:
        raise ValueError(
            "Unsupported target coordinate schema. Use manual distance_cm input."
        )
    return 22, 23


def distances(p):
    import duckdb

    info = json.loads((p / "meta/info.json").read_text())
    x, y = index_pair(info)
    paths = sorted(str(p) for p in (p / "data").rglob("*.parquet"))
    if not paths:
        raise ValueError("No Parquet shards found")
    con = duckdb.connect(config={"threads": 1})
    try:
        rows = con.execute(
            f"""SELECT episode_index, "observation.environment_state"[{x}], "observation.environment_state"[{y}]
          FROM read_parquet(?) WHERE frame_index=0 ORDER BY episode_index""",
            [paths],
        ).fetchall()
    finally:
        con.close()
    if (
        not rows
        or len(rows) != len(set(row[0] for row in rows))
        or len(rows) != info["total_episodes"]
    ):
        raise ValueError("Expected exactly one first frame per episode")
    out = [(i, 100 * math.hypot(x - 0.0388353, y)) for i, x, y in rows]
    if any(not math.isfinite(r) or r <= 0 or r > 100 for _, r in out):
        raise ValueError("Check coordinates and units")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "dataset",
        type=Path,
        help="Local SO-101 Nexus dataset root with data/ and meta/info.json",
    )
    args = ap.parse_args()
    try:
        rows = distances(args.dataset)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        ap.error(str(exc))
    w = csv.writer(sys.stdout)
    w.writerow(["episode", "distance_cm"])
    w.writerows(rows)
