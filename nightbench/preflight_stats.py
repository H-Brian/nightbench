"""Check saved spreads against exact extrema over every local motion row."""

import json
from itertools import islice
from pathlib import Path

import duckdb
import numpy as np

from .mix_data import _VECTORS, _rows, _schema


class _Incomplete(ValueError):
    """Safe to display without disclosing paths or file contents."""


def _result(status, message, **details):
    return {
        "id": "constant_stats",
        "status": status,
        "message": message,
        "details": details,
    }


def _saved(info, stats):
    for key in ("total_frames", "total_episodes"):
        if type(info.get(key)) is not int or info[key] < 1:
            raise _Incomplete("Expected positive frame and episode counts.")

    spreads = {}
    for key in _VECTORS:
        spec = info["features"][key]
        entry = stats[key]
        count = entry["count"]
        if (
            not isinstance(count, list)
            or len(count) != 1
            or type(count[0]) is not int
            or count[0] != info["total_frames"]
        ):
            raise _Incomplete(f"Saved {key} count must cover the entire collection.")
        if not spec.get("shape") or spec.get("dtype") != "float32":
            raise _Incomplete("Expected float32 state and action vectors.")
        for field in ("std", "min", "max", "mean"):
            if field != "std" and field not in entry:
                continue
            values = entry[field]
            if not (
                isinstance(values, list)
                and values
                and all(type(v) in (int, float) for v in values)
                and [len(values)] == spec["shape"]
                and np.isfinite(np.asarray(values, dtype=np.float64)).all()
            ):
                raise _Incomplete(f"Invalid or incomplete {field} for {key}.")
        if min(entry["std"]) < 0:
            raise _Incomplete("Saved standard deviations cannot be negative.")
        spreads[key] = np.asarray(entry["std"], dtype=np.float64)
    _schema(info, [len(spreads[key]) for key in _VECTORS])
    return spreads


def _extrema(paths, info, spreads):
    low = {key: np.full(len(std), np.inf) for key, std in spreads.items()}
    high = {key: -values for key, values in low.items()}
    episodes = frames = next_frame = 0
    with duckdb.connect() as db:
        # Verifies each shard's physical types before DuckDB can coerce them.
        fields, rows = _rows(db, paths, {})
        while batch := list(islice(rows, 4096)):
            for episode, frame, *_ in batch:
                if episode == episodes:
                    episodes += 1
                    next_frame = 0
                if episode != episodes - 1 or frame != next_frame or not episodes:
                    raise _Incomplete(
                        "Incomplete or repeated episode or frame indices."
                    )
                next_frame += 1
            frames += len(batch)
            for key in _VECTORS:
                pos = fields.index(key)
                values = np.asarray([row[pos] for row in batch], dtype=np.float64)
                if (
                    values.shape != (len(batch), len(spreads[key]))
                    or not np.isfinite(values).all()
                ):
                    raise _Incomplete(
                        "Expected complete, finite state and action rows."
                    )
                low[key] = np.minimum(low[key], values.min(axis=0))
                high[key] = np.maximum(high[key], values.max(axis=0))
    if episodes != info["total_episodes"] or frames != info["total_frames"]:
        raise _Incomplete("Local row or episode counts differ from meta/info.json.")
    return {key: low[key] == high[key] for key in _VECTORS}


def check_stats(root: Path, info: dict) -> dict:
    """Compare whole-collection extrema to saved standard deviations, read-only."""
    root = Path(root).absolute()
    path = root / "meta/stats.json"
    try:
        if not path.is_file():
            return _result("skipped", "No local meta/stats.json to compare.")
        paths = sorted(str(p) for p in (root / "data").rglob("*.parquet"))
        if not paths:
            return _result("skipped", "No local motion Parquet files to compare.")
        stats = json.loads(path.read_text(encoding="utf-8"))
        spreads = _saved(info, stats)
        fixed = _extrema(paths, info, spreads)
    except (OSError, duckdb.Error, UnicodeError, json.JSONDecodeError):
        return _result("error", "Could not read the saved statistics or motion files.")
    except _Incomplete as exc:
        return _result("uncertain", str(exc))
    except (KeyError, TypeError, AttributeError, OverflowError, ValueError):
        return _result(
            "uncertain",
            "Check counts, contiguous indices, finite float32 vectors and saved "
            "statistics for both observation.state and action.",
        )

    # No threshold or variance formula. A positive saved spread may reflect
    # rounding, a deliberate floor, or a different population of recordings.
    findings = [
        {"feature": key, "index": int(i), "saved_std": float(std[i])}
        for key, std in spreads.items()
        for i in np.flatnonzero(fixed[key] & (std > 0))
    ]
    constant = sum(int(mask.sum()) for mask in fixed.values())
    if findings:
        message = (
            f"Positive saved standard deviation on {len(findings)} of {constant} "
            "constant channels. Check how the statistics were computed."
        )
    elif constant:
        message = "Every constant channel has zero saved standard deviation."
    else:
        message = "No state or action channel stayed constant across all frames."
    return _result(
        "review" if findings else "clear",
        message,
        frames=info["total_frames"],
        episodes=info["total_episodes"],
        channels=sum(map(len, spreads.values())),
        constant_channels=constant,
        flagged_channels=len(findings),
        findings=findings,
    )
