"""Fingerprint local LeRobot trajectories without reading image or video data."""

import hashlib
import json
import math
import re
import struct
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import duckdb
import numpy as np

_VECTORS = ("observation.state", "action")
_LABELS = ("next.reward", "next.success", "next.done")


def _task_hash(texts):
    if (
        not isinstance(texts, list)
        or not texts
        or not all(isinstance(t, str) for t in texts)
    ):
        return None
    return hashlib.sha256(json.dumps(texts, separators=(",", ":")).encode()).hexdigest()


def _tasks(db, root):
    """Read v3 per-episode instructions or the v2 index-to-text mapping."""
    episodes = {}
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        table = db.read_parquet(str(path))
        if "tasks" not in table.columns:
            continue
        for eid, texts in table.select("episode_index", "tasks").fetchall():
            if type(eid) is not int or eid < 0 or eid in episodes:
                raise ValueError("Invalid episode index in task metadata")
            episodes[eid] = _task_hash(texts)

    mapping = {}
    path = root / "meta/tasks.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if not line.strip():
                    continue
                entry = json.loads(line)
                idx = entry["task_index"]
                if (
                    type(idx) is not int
                    or idx < 0
                    or idx in mapping
                    or not isinstance(entry["task"], str)
                ):
                    raise ValueError("Invalid task mapping")
                mapping[idx] = entry["task"]
    return episodes, mapping


def _batches(cursor):
    while batch := cursor.fetchmany(4096):
        yield from batch


def _rows(db, paths, task_mapping):
    # Check each physical schema before a multi-file read can cast one shard
    # to the first shard's types, which would destroy exact-match semantics.
    required = ["episode_index", "frame_index", *_VECTORS]
    extras = set(_LABELS)
    if task_mapping:
        extras.add("task_index")
    for path in paths:
        table = db.read_parquet(path)
        schema = dict(zip(table.columns, map(str, table.types)))
        if not set(required).issubset(schema):
            raise ValueError("Missing required motion columns")
        for key in _VECTORS:
            if not re.fullmatch(r"FLOAT\[\d*\]", schema[key]):
                raise ValueError(f"Expected float32 vectors in {key}")
        if any(
            not re.fullmatch(r"U?(TINYINT|SMALLINT|INTEGER|BIGINT)", schema[k])
            for k in required[:2]
        ):
            raise ValueError("Expected integer episode and frame indices")
        extras.intersection_update(schema)

    columns = required + sorted(extras)
    # Only project the named fields. Allow one episode to span multiple files.
    db.read_parquet(paths).create_view("samples")
    fields = ", ".join(f'"{field}"' for field in columns)
    cursor = db.execute(f"SELECT {fields} FROM samples ORDER BY 1, 2")
    return columns, _batches(cursor)


def _annotations(columns, task, task_mapping):
    annotations = {}
    for key in _LABELS:
        if key not in columns:
            continue
        values = np.asarray(columns[key], dtype="<f8")
        if (
            values.shape in ((len(values),), (len(values), 1))
            and np.isfinite(values).all()
        ):
            annotations[key] = hashlib.sha256(values.tobytes()).hexdigest()
    if task is None and "task_index" in columns:
        indexes = dict.fromkeys(columns["task_index"])
        task = _task_hash([task_mapping.get(i) for i in indexes])
    if task is not None:
        annotations["tasks"] = task
    return annotations


def _schema(info, widths):
    features = info.get("features", {})
    if not isinstance(features, dict) or not all(
        isinstance(v, dict) for v in features.values()
    ):
        raise ValueError("Invalid features in meta/info.json")
    fps = info.get("fps")
    if fps is not None and (
        type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0
    ):
        raise ValueError("Invalid frame rate")
    out = {
        "fps": fps,
        "cameras": sorted(
            k for k, v in features.items() if v.get("dtype") in ("video", "image")
        ),
    }
    for key, label, width in zip(_VECTORS, ("state", "action"), widths):
        spec = features.get(key, {})
        shape = spec.get("shape", [width])
        if (
            shape != [width]
            or type(shape[0]) is not int
            or spec.get("dtype", "float32") != "float32"
        ):
            raise ValueError(f"{key} disagrees with meta/info.json")
        names = spec.get("names")
        if isinstance(names, dict) and len(names) == 1:
            names = next(iter(names.values()))
        if names is not None and (
            not isinstance(names, list)
            or len(names) != width
            or not all(isinstance(n, str) for n in names)
        ):
            raise ValueError(f"Invalid channel names for {key}")
        out[label + "_names"] = names
        out[label + "_width"] = width
    return out


def load_source(root: Path) -> tuple[dict, dict[int, dict]]:
    """Return schema and episode signatures. IDs remain local to this source."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if not isinstance(info, dict) or any(
        type(info.get(k)) is not int or info[k] <= 0
        for k in ("total_episodes", "total_frames")
    ):
        raise ValueError("Expected positive episode and frame counts in meta/info.json")
    paths = sorted(str(p) for p in (root / "data").rglob("*.parquet"))
    if not paths:
        raise ValueError("Mix needs local data/ Parquet files")

    episodes = {}
    widths = None
    with duckdb.connect() as db:
        tasks, mapping = _tasks(db, root)
        fields, rows = _rows(db, paths, mapping)
        for eid, group in groupby(rows, key=itemgetter(0)):
            if type(eid) is not int or eid < 0:
                raise ValueError("Invalid episode index")
            columns = dict(zip(fields, zip(*group)))
            count = len(columns["frame_index"])
            if columns["frame_index"] != tuple(range(count)):
                raise ValueError(f"Invalid or repeated frame indices for episode {eid}")
            digest = hashlib.sha256()
            constant = False
            shape = []
            for key in _VECTORS:
                values = np.asarray(columns[key], dtype="<f4")
                if (
                    values.ndim != 2
                    or not values.shape[1]
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Expected finite nonempty {key} vectors")
                shape.append(values.shape[1])
                digest.update(struct.pack("<QQ", *values.shape))
                digest.update(values.tobytes())
                if not (values != values[0]).any():
                    constant = True
            if widths is not None and widths != shape:
                raise ValueError("Inconsistent vector widths across episodes")
            widths = shape
            episodes[eid] = {
                "motion": digest.hexdigest(),
                "frames": count,
                "constant": constant,
                "annotations": _annotations(columns, tasks.get(eid), mapping),
            }

    if (
        len(episodes) != info["total_episodes"]
        or sum(e["frames"] for e in episodes.values()) != info["total_frames"]
    ):
        raise ValueError("Trajectory counts differ from meta/info.json")
    return _schema(info, widths), episodes
