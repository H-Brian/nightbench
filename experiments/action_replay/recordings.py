"""Read exact timestamped frames in the three selected shards."""

import json
from pathlib import Path

import av
import duckdb
import numpy as np


def load_rows(root):
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_bytes())
    names = info["features"]["observation.state"]["names"]
    if (
        info["features"]["action"]["names"] != names
        or info["fps"] != 30
        or len(names) != 12
    ):
        raise ValueError("Unexpected dataset schema")
    if names[2:5] != [
        "left_elbow_flex.pos",
        "left_wrist_flex.pos",
        "left_wrist_roll.pos",
    ] or any(not x.startswith("right_") for x in names[6:]):
        raise ValueError("Unexpected arm order")
    rows = (
        duckdb.read_parquet(str(root / "data/chunk-000/file-000.parquet"))
        .order("episode_index, frame_index")
        .fetchnumpy()
    )
    meta = (
        duckdb.read_parquet(str(root / "meta/episodes/chunk-000/file-000.parquet"))
        .order("episode_index")
        .fetchnumpy()
    )
    if (
        len(rows["index"]) != info["total_frames"]
        or len(meta["length"]) != info["total_episodes"]
    ):
        raise ValueError("Partial recordings")
    np.testing.assert_array_equal(rows["index"], np.arange(len(rows["index"])))
    return rows, meta, np.stack(rows["observation.state"]), np.stack(rows["action"])


def decode(root, camera, targets):
    src = Path(root) / "videos" / camera / "chunk-000/file-000.mp4"
    with av.open(str(src)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        for position in sorted(set(targets)):
            ticks = position / (stream.time_base * 30)
            if ticks != int(ticks):
                raise ValueError("Non-integer PTS")
            container.seek(int(ticks), stream=stream)
            for frame in container.decode(stream):
                if frame.pts >= ticks:
                    break
            else:
                raise ValueError("Missing frame")
            if frame.pts != ticks:
                raise ValueError("Wrong video frame")
            yield position, frame.to_ndarray(format="rgb24")


def scenes(root, cameras, n=16, start_ep=0):
    rows, meta, s, y = load_rows(root)
    keys = list(cameras)
    targets = []
    for ep in range(start_ep, n):
        if meta["episode_index"][ep] != ep:
            raise ValueError("Missing episode")
        length = int(meta["length"][ep])
        for fraction in (0.2, 0.5, 0.75):
            frame = int(length * fraction)
            i = int(meta["dataset_from_index"][ep]) + frame
            if (
                frame + 100 > length
                or rows["episode_index"][i] != ep
                or rows["frame_index"][i] != frame
            ):
                raise ValueError("Incomplete target or wrong frame")
            if abs(float(rows["timestamp"][i]) - frame / 30) > 1e-4:
                raise ValueError("Incorrect row timestamp")
            pos = {}
            for k in keys:
                prefix = "videos/" + k + "/"
                if any(meta[prefix + x + "_index"][ep] != 0 for x in ["chunk", "file"]):
                    raise ValueError("Outside first shard")
                start = float(meta[prefix + "from_timestamp"][ep]) * 30
                if abs(start - round(start)) > 0.01:
                    raise ValueError("Unaligned camera")
                pos[k] = round(start) + frame
            targets.append((ep, frame, i, pos))
    frames = {k: dict(decode(root, k, [p[k] for _, _, _, p in targets])) for k in keys}
    for ep, frame, i, pos in targets:
        yield ep, frame, s[i], y[i : i + 100], {k: frames[k][pos[k]] for k in keys}
