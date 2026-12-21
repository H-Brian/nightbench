"""Shared read-only validation for trusted LeRobot v3 inputs."""

import json
from collections import defaultdict
from math import isfinite

import pyarrow.parquet as pq

TOL = 0.0001


def ranges(ids):
    spans = []
    for i in sorted(set(ids)):
        if spans and spans[-1][1] + 1 == i:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return spans


def local(root, p):
    p = p.resolve(strict=True)
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("Expected regular file inside dataset")
    return p


def rows(root, folder, cols):
    paths = sorted((root / folder).rglob("*.parquet"))
    for p in paths:
        yield from pq.ParquetFile(local(root, p)).read(columns=cols).to_pylist()


def groups(root):
    info = json.loads(local(root, root / "meta/info.json").read_text())
    if (
        info["video_path"]
        != "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    ):
        raise ValueError("Only the conventional MP4 layout is supported")
    cameras = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    if not cameras or any("/" in k or k in (".", "..") for k in cameras):
        raise ValueError("Expected ordinary video keys")
    eps = sorted(
        rows(root, "meta/episodes", None), key=lambda r: r["dataset_from_index"]
    )
    commands = sorted(
        rows(root, "data", ["index", "episode_index", "frame_index", "timestamp"]),
        key=lambda r: r["index"],
    )
    if (
        len(commands) != info["total_frames"]
        or len(eps) != info["total_episodes"]
        or not eps
    ):
        raise ValueError("Incomplete recording")
    spans = defaultdict(list)
    next_row = 0
    for ep in eps:
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        if (
            start != next_row
            or end - start != ep["length"]
            or end > len(commands)
            or start >= end
        ):
            raise ValueError("Expected contiguous command ranges")
        subset = commands[start:end]
        for i, r in enumerate(subset):
            if (r["index"], r["episode_index"], r["frame_index"]) != (
                start + i,
                ep["episode_index"],
                i,
            ):
                raise ValueError("Unexpected command order")
        for cam in cameras:
            prefix = f"videos/{cam}/"
            key = (cam, ep[prefix + "chunk_index"], ep[prefix + "file_index"])
            origin = ep[prefix + "from_timestamp"]
            if not isfinite(origin):
                raise ValueError("Invalid video origin")
            spans[key].extend((r["index"], origin + r["timestamp"]) for r in subset)
        next_row = end
    if next_row != len(commands):
        raise ValueError("Unmapped rows")
    for (cam, chunk, file), queries in spans.items():
        name = info["video_path"].format(
            video_key=cam, chunk_index=chunk, file_index=file
        )
        yield (cam, chunk, file), local(root, root / name), queries, info["fps"]
