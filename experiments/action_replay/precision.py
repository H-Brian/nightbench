"""Check a complete local LeRobot collection for variation caused by rounding."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np


def replay_stats(values, lengths):
    """Reconstruct a per-episode float32 moment calculation and weighted merge."""
    if values.dtype != np.float32 or values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Need finite float32 rows")
    counts = np.asarray(lengths)
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or not counts.size
        or counts.min() < 1
        or counts.sum() != len(values)
    ):
        raise ValueError("Invalid episode lengths")
    chunks = np.split(np.ascontiguousarray(values), np.cumsum(counts)[:-1])
    means = np.stack([a.mean(axis=0) for a in chunks])
    squares = np.stack([(a**2).mean(axis=0) for a in chunks])
    spreads = np.sqrt(np.maximum(0, squares - means**2))
    weights = counts.astype(np.int64)[:, None]
    mean = (means * weights).sum(axis=0) / len(values)
    variance = ((spreads**2 + (means - mean) ** 2) * weights).sum(axis=0) / len(values)
    return means, spreads, mean, np.sqrt(variance)


def inspect(root):
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_bytes())
    stats = json.loads((root / "meta/stats.json").read_bytes())
    paths = sorted(str(p) for p in (root / "data").rglob("*.parquet"))
    if not paths:
        raise ValueError("No local Parquet files")
    raw = (
        duckdb.read_parquet(paths)
        .project('episode_index, frame_index, "observation.state", action')
        .order("episode_index,frame_index")
        .fetchnumpy()
    )
    if any(np.ma.is_masked(x) for x in raw.values()):
        raise ValueError("Null rows")
    ep, frames = raw["episode_index"], raw["frame_index"]
    ids, counts = np.unique(ep, return_counts=True)
    expected = np.arange(len(ep)) - np.repeat(np.cumsum(counts) - counts, counts)
    if (
        ep.dtype.kind not in "iu"
        or frames.dtype.kind not in "iu"
        or len(ep) != info["total_frames"]
        or not np.array_equal(ids, np.arange(info["total_episodes"]))
        or not np.array_equal(frames, expected)
    ):
        raise ValueError("Incomplete or duplicate rows")
    result = {"episodes": len(ids), "frames": len(ep)}
    for key in ["observation.state", "action"]:
        x = np.stack(raw[key])
        names = info["features"][key]["names"]
        _, _, mean, spread = replay_stats(x, counts)
        stable = x.std(0, dtype=np.float64)
        saved = np.array(stats[key]["std"])
        saved_mean = np.array(stats[key]["mean"])
        if (
            len(names) != x.shape[1]
            or not (saved.shape == saved_mean.shape == stable.shape)
            or not np.isfinite([saved, saved_mean]).all()
            or np.any(saved < 0)
        ):
            raise ValueError("Inconsistent channel stats")
        fixed = np.ptp(x, axis=0) == 0
        result[key] = {
            "channels": len(names),
            "constant_indices": np.flatnonzero(fixed).tolist(),
            "constant_positive_spread": np.flatnonzero(fixed & (saved > 0)).tolist(),
            "reproduced_mean_and_std": bool(
                np.array_equal(saved.astype("f"), spread.astype("f"))
                and np.array_equal(saved_mean.astype("f"), mean.astype("f"))
            ),
            "details": [
                {
                    "index": i,
                    "name": name,
                    "fixed": bool(fixed[i]),
                    "stored": float(saved[i]),
                    "recreated": float(spread[i]),
                    "direct": float(stable[i]),
                }
                for i, name in enumerate(names)
            ],
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--details", action="store_true")
    args = cli.parse_args()
    result = inspect(args.dataset)
    if not args.details:
        for key in ["observation.state", "action"]:
            del result[key]["details"]
    print(json.dumps(result, indent=2, allow_nan=False))
