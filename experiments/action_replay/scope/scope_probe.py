"""Compare a LeRobot processor with complete data and the configured episode subset."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load_file

FEATURES = ("observation.state", "action")
FIELDS = ("min", "max", "mean", "std")


def select(episodes, ids):
    if ids is None:
        return np.ones(len(episodes), dtype=bool)
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or i < 0 for i in ids)
        or len(set(ids)) != len(ids)
        or not set(ids).issubset(np.unique(episodes))
    ):
        raise ValueError("Expected unique episode IDs present in the data")
    return np.isin(episodes, ids)


def check(values, mask, saved, published, names, details=False):
    """Use float32 for exact published comparisons and float64 for row moments."""
    x = np.asarray(values, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != len(names)
        or not np.isfinite(x).all()
        or mask.shape != (len(x),)
        or mask.dtype != np.bool_
        or not mask.any()
    ):
        raise ValueError("Invalid state or action rows")
    train = x[mask]
    for stats in (saved, published):
        for field in FIELDS:
            v = np.asarray(stats[field])
            if (
                v.shape != (x.shape[1],)
                or v.dtype.kind not in "fiu"
                or not np.isfinite(v).all()
            ):
                raise ValueError(f"Invalid {field} vector")
        if np.any(np.asarray(stats["min"]) > stats["max"]) or np.any(
            np.asarray(stats["std"]) < 0
        ):
            raise ValueError("Inconsistent bounds or negative spread")
        count = np.asarray(stats["count"])
        if (
            count.shape != (1,)
            or not np.isfinite(count[0])
            or count[0] < 1
            or count[0] != int(count[0])
        ):
            raise ValueError("Invalid frame count")
    if published["count"][0] != len(x):
        raise ValueError("Published frame count disagrees with the rows")

    def summary(a):
        return {k: getattr(a, k)(axis=0) for k in FIELDS}

    full, selected = summary(x), summary(train)
    saved = {k: np.asarray(v, dtype=np.float32).astype(float) for k, v in saved.items()}
    bounds = (saved["min"] < selected["min"]) | (saved["max"] > selected["max"])
    out = {
        "channels": len(names),
        "saved_count": int(saved["count"][0]),
        "matches_published_float32": all(
            np.array_equal(saved[k], np.asarray(published[k], dtype=np.float32))
            for k in (*FIELDS, "count")
        ),
        "outside_selected_range": np.flatnonzero(bounds).tolist(),
        "constant_in_selection": np.flatnonzero(
            selected["min"] == selected["max"]
        ).tolist(),
    }
    for label, stats, rows in (("full", full, x), ("selected", selected, train)):
        out[label] = {
            "count_matches": len(rows) == saved["count"].item(),
            "bounds_match": all(
                np.array_equal(stats[k], saved[k]) for k in ("min", "max")
            ),
            "max_abs_mean_diff": round(
                float(abs(saved["mean"] - stats["mean"]).max()), 8
            ),
            "max_abs_std_diff": round(float(abs(saved["std"] - stats["std"]).max()), 8),
        }
    if details:
        out["per_channel"] = [
            {
                "name": n,
                **{
                    k: {field: float(v[field][i]) for field in FIELDS}
                    for k, v in (
                        ("saved", saved),
                        ("selected", selected),
                        ("full", full),
                    )
                },
            }
            for i, n in enumerate(names)
        ]
    return out


def inspect(root, model, details=False):
    def read(path):
        return json.loads(path.read_bytes())

    info = read(root / "meta/info.json")
    stats = read(root / "meta/stats.json")
    subset = read(model / "train_config.json")["dataset"]["episodes"]
    steps = read(model / "policy_preprocessor.json")["steps"]
    normalizers = [s for s in steps if s.get("registry_name") == "normalizer_processor"]
    if len(normalizers) != 1:
        raise ValueError("Expected one normalizer")
    step = normalizers[0]
    config = step["config"]
    keys = config.get("normalize_observation_keys")
    if keys is not None and FEATURES[0] not in keys:
        raise ValueError("State is excluded by the processor")
    name = step["state_file"]
    if not name.endswith(".safetensors") or Path(name).name != name or "\\" in name:
        raise ValueError("Expected a local normalizer tensor file")
    path = model / name
    if path.is_symlink() or path.stat().st_size > 8_000_000:
        raise ValueError("Use a regular processor file below 8 MB")
    tensors = load_file(str(path))
    files = sorted(str(p) for p in (root / "data").rglob("*.parquet"))
    if not files:
        raise ValueError("Expected local LeRobot data shards")
    raw = (
        duckdb.read_parquet(files)
        .project('episode_index, frame_index, "observation.state", action')
        .order("episode_index, frame_index")
        .fetchnumpy()
    )
    if any(np.ma.is_masked(x) for x in raw.values()):
        raise ValueError("Null rows")
    ids, frames = raw["episode_index"], raw["frame_index"]
    if (
        ids.dtype.kind not in "iu"
        or frames.dtype.kind not in "iu"
        or len(ids) != info["total_frames"]
        or not np.array_equal(np.unique(ids), np.arange(info["total_episodes"]))
        or np.any(frames[np.r_[True, ids[1:] != ids[:-1]]] != 0)
        or np.any(np.diff(frames)[ids[1:] == ids[:-1]] != 1)
    ):
        raise ValueError("Expected complete episodes and consecutive frames")
    mask = select(ids, subset)
    result = {
        "episodes": info["total_episodes"],
        "frames": len(ids),
        "selected_episodes": len(np.unique(ids[mask])),
        "selected_frames": int(mask.sum()),
    }
    for feature, kind in zip(FEATURES, ("STATE", "ACTION")):
        names = info["features"][feature]["names"]
        if (
            not isinstance(names, list)
            or config["features"][feature]["shape"] != [len(names)]
            or config["norm_map"].get(kind) != "MEAN_STD"
        ):
            raise ValueError(f"Expected named MEAN_STD channels for {feature}")
        values = np.stack(raw[feature])
        if values.dtype != np.float32:
            raise ValueError("Only float32 observations and actions supported")
        saved = {k: tensors[f"{feature}.{k}"] for k in (*FIELDS, "count")}
        result[feature] = check(values, mask, saved, stats[feature], names, details)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("policy", type=Path)
    cli.add_argument(
        "--details", action="store_true", help="Show actual channel bounds and moments"
    )
    args = cli.parse_args()
    try:
        print(
            json.dumps(
                inspect(args.dataset, args.policy, args.details),
                indent=2,
                allow_nan=False,
            )
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OSError,
        duckdb.Error,
        SafetensorError,
    ) as exc:
        cli.error(str(exc))
