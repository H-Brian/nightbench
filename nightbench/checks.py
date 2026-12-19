"""Extract direct evidence before connecting episodes into suggested groups."""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np


def video(paths, fps):
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame rate in meta/info.json")
    assets = defaultdict(list)
    ids = set()
    cameras = None
    with duckdb.connect() as db:
        for path in paths:
            table = db.read_parquet(str(path))
            prefixes = sorted(
                k.removesuffix("file_index")
                for k in table.columns
                if k.startswith("videos/") and k.endswith("/file_index")
            )
            if not prefixes:
                raise ValueError("Missing video references. Try --method motion.")
            if cameras is not None and cameras != prefixes:
                raise ValueError("Inconsistent camera columns across metadata shards")
            cameras = prefixes
            fields = ["episode_index"] + [
                p + k
                for p in prefixes
                for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
            ]
            cols = ['"' + k.replace('"', '""') + '"' for k in fields]
            for episode, *values in table.select(*cols).fetchall():
                if type(episode) is not int or episode < 0 or episode in ids:
                    raise ValueError(f"Invalid or repeated episode ID {episode}")
                ids.add(episode)
                for i, prefix in enumerate(prefixes):
                    chunk, file, start, end = values[i * 4 : i * 4 + 4]
                    if any(type(v) is not int or v < 0 for v in (chunk, file)):
                        raise ValueError(f"Invalid video index for episode {episode}")
                    if any(
                        type(v) not in (int, float) or not math.isfinite(v) or v < 0
                        for v in (start, end)
                    ):
                        raise ValueError(f"Invalid timestamp for episode {episode}")
                    lo, hi = round(start * fps), round(end * fps)
                    if hi <= lo:
                        raise ValueError(f"Empty video range in episode {episode}")
                    assets[(prefix[7:-1], chunk, file)].append((lo, hi, episode))
    hits = []
    for (camera, chunk, file), ranges in sorted(assets.items()):
        active = []
        for lo, hi, i in sorted(ranges):
            active = [(end, j) for end, j in active if end > lo]
            for end, j in active:
                hits.append(
                    (
                        i,
                        j,
                        {
                            "kind": "video",
                            "camera": camera,
                            "chunk": chunk,
                            "file": file,
                            "start_frame": lo,
                            "end_exclusive": min(hi, end),
                        },
                    )
                )
            active.append((hi, i))
    return ids, hits


def trajectories(paths):
    return _read_rows(paths)[0]


def _read_rows(paths):
    if not paths:
        raise ValueError("Motion scan needs local data/ Parquet files.")
    with duckdb.connect() as db:
        db.read_parquet([str(p) for p in paths]).create_view("samples")
        r = db.execute(
            'SELECT episode_index, frame_index, "observation.state" AS s, action AS a FROM samples ORDER BY 1,2'
        ).fetchnumpy()
    if not len(r["episode_index"]) or any(np.ma.is_masked(x) for x in r.values()):
        raise ValueError("Empty or incomplete trajectory table")
    for k in ("episode_index", "frame_index"):
        if r[k].dtype.kind not in "iu" or np.min(r[k]) < 0:
            raise ValueError(f"Bad {k}")
    parts = []
    for k in ("s", "a"):
        if any(np.ma.is_masked(v) for v in r[k]):
            raise ValueError("Missing values in a trajectory")
        v = np.stack(r[k])
        if (
            v.dtype != np.float32
            or v.ndim != 2
            or v.shape[1] == 0
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected finite float32 vectors for state and action")
        parts.append(v)
    data = np.ascontiguousarray(np.column_stack(parts), dtype="<f4")
    ids, start = np.unique(r["episode_index"], return_index=True)
    out = {}
    for episode, lo, hi in zip(ids, start, [*start[1:], len(data)]):
        if not np.array_equal(r["frame_index"][lo:hi], np.arange(hi - lo)):
            raise ValueError(f"Noncontiguous frame indices for episode {episode}")
        out[int(episode)] = data[lo:hi]
    return out, parts[0].shape[1]


def read_motion(root, info=None):
    root = Path(root)
    if info is None:
        info = _info(root)
    seq, width = _read_rows(sorted((root / "data").rglob("*.parquet")))
    if len(seq) != info["total_episodes"] or sum(map(len, seq.values())) != info.get(
        "total_frames"
    ):
        raise ValueError("Trajectory counts differ from meta/info.json")
    return seq, width


def skip_holds(episodes, count):
    """Ignore a declared number of extra copies after the last original sample."""
    if type(count) is not int or count < 0:
        raise ValueError("Expected a nonnegative integer trailing hold")
    if not count:
        return episodes
    trimmed = {}
    for key, clip in episodes.items():
        if len(clip) <= count or not np.all(clip[-count:] == clip[-count - 1]):
            raise ValueError(f"Episode {key} lacks {count} repeated final rows")
        trimmed[key] = clip[:-count]
    return trimmed


def motion(episodes, minimum):
    """Find longest nonconstant proper suffix/prefix match per ordered pair."""
    if minimum < 2:
        raise ValueError("Minimum must be at least two frames")
    prefixes = defaultdict(list)
    for j, v in episodes.items():
        if len(v) > minimum:
            prefixes[v[:minimum].tobytes()].append(j)
    hits = {}
    for i, v in episodes.items():
        for start in range(1, len(v) - minimum + 1):
            for j in prefixes.get(v[start : start + minimum].tobytes(), ()):
                length = len(v) - start
                if j == i or length >= len(episodes[j]) or (i, j) in hits:
                    continue
                part = v[start:]
                if (
                    np.any(part != part[0])
                    and part.tobytes() == episodes[j][:length].tobytes()
                ):
                    hits[i, j] = {
                        "kind": "motion",
                        "before": i,
                        "after": j,
                        "shared_frames": length,
                        "before_start": start,
                        "after_start": 0,
                    }
    return [(i, j, v) for (i, j), v in hits.items()]


def combine(ids, hits):
    if not ids:
        raise ValueError("No episodes available")
    parent = {i: i for i in ids}

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    evidence = defaultdict(list)
    for i, j, record in hits:
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
        evidence[tuple(sorted((i, j)))].append(record)
    groups = defaultdict(list)
    for i in sorted(ids):
        groups[root(i)].append(i)
    return {
        "episodes": len(ids),
        "overlapping_pairs": len(evidence),
        "group_count": len(groups),
        "groups": list(groups.values()),
        "links": [
            {"episodes": list(k), "evidence": items}
            for k, items in sorted(evidence.items())
        ],
    }


def _info(root):
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        raise TypeError("Invalid meta/info.json")
    total = info.get("total_episodes")
    if type(total) is not int or total < 1:
        raise ValueError("Missing or invalid total_episodes in meta/info.json")
    return info


def scan(root, method="video", minimum=9, *, trailing_hold=0):
    root = Path(root)
    info = _info(root)
    total = info["total_episodes"]
    if method not in ("motion", "video", "both"):
        raise ValueError("Unknown method")
    if trailing_hold and method == "video":
        raise ValueError("Use --trailing-hold with motion or both")
    hits = []
    ids = None
    if method in ("video", "both"):
        fps = info.get("fps")
        for spec in info.get("features", {}).values():
            if (
                spec.get("dtype") == "video"
                and (spec.get("info") or {}).get("video.fps", fps) != fps
            ):
                raise ValueError("Mixed camera frame rates are unsupported.")
        ids, hits = video(sorted((root / "meta/episodes").rglob("*.parquet")), fps)
        if len(ids) != total:
            raise ValueError("Incomplete episode metadata")
    if method in ("motion", "both"):
        seq, _ = read_motion(root, info)
        if ids is not None and set(seq) != ids:
            raise ValueError("Motion and video episode IDs disagree")
        ids = set(seq)
        hits.extend(motion(skip_holds(seq, trailing_hold), minimum))
    result = combine(ids, hits)
    result["method"] = method
    if method != "video":
        result["minimum_motion_frames"] = minimum
    if trailing_hold:
        result["ignored_trailing_rows_per_episode"] = trailing_hold
    result["scope"] = (
        "Evidence of overlap only. Unlinked clips may still share a recording."
    )
    return result


def propose(result, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("Expected a fraction between zero and one")
    groups = result["groups"].copy()
    if len(groups) < 2:
        raise ValueError(
            "Every episode is connected. No split can keep all groups intact."
        )
    random.Random(seed).shuffle(groups)
    target = max(1, round(fraction * result["episodes"]))
    train, test = [], []
    for i, group in enumerate(groups):
        if i < len(groups) - 1 and (
            not test or abs(len(test) + len(group) - target) < abs(len(test) - target)
        ):
            test.extend(group)
        else:
            train.extend(group)
    assert train and test and not set(test).intersection(train)
    return {"train": sorted(train), "evaluation": sorted(test)}


def check(result, split):
    """Check an existing train/evaluation split for direct overlaps and group exposure."""
    if not isinstance(split, dict):
        raise TypeError("Expected an object with train and evaluation lists")
    for key in ["train", "evaluation"]:
        values = split.get(key)
        if (
            not isinstance(values, list)
            or any(type(i) is not int for i in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"Expected a {key} list of distinct integer episode IDs")
    train, test = map(set, (split["train"], split["evaluation"]))
    if not train or not test:
        raise ValueError("Both lists must include at least one episode")
    missing = (train | test) - {x for group in result["groups"] for x in group}
    if missing:
        raise ValueError(f"Unknown episode IDs {sorted(missing)}")
    crossing = []
    direct = set()
    for link in result["links"]:
        i, j = link["episodes"]
        if (i in train and j in test) or (j in train and i in test):
            crossing.append([i, j])
            direct.update(test & {i, j})
    exposed = sorted(
        i for g in result["groups"] if train.intersection(g) for i in g if i in test
    )
    return {
        "unassigned_count": result["episodes"] - len(train | test),
        "train_count": len(train),
        "evaluation_count": len(test),
        "same_episode": sorted(train & test),
        "directly_overlapping_pairs": crossing,
        "evaluation_with_direct_overlap": sorted(direct),
        "evaluation_connected_to_training": exposed,
    }
