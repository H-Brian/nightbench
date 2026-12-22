"""Check the pinned rollout export's row/episode boundaries and decode the wrist stream."""

import json
import sys
from collections import Counter
from pathlib import Path

import av
import pyarrow.parquet as pq


def require(cond, message):
    if not cond:
        raise ValueError(message)


def verify(root):
    info = json.loads((root / "meta/info.json").read_text())
    cam = "observation.images.wrist"
    rate = info["fps"]
    require(rate == 30 and info["features"][cam]["shape"] == [480, 640, 3], "unexpected camera")
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    labels = {r["task_index"]: r["__index_level_0__"] for r in tasks}
    data = sorted((root / "data").rglob("*.parquet"))
    idx = sorted((root / "meta/episodes").rglob("*.parquet"))
    videos = sorted((root / "videos" / cam).rglob("*.mp4"))
    require(len(data) == len(idx) == len(videos) == 12, "expected 12 aligned shards")
    stats = {
        "fps": rate,
        "camera": cam,
        "resolution": [640, 480],
        "episodes": 0,
        "rows": 0,
        "decoded": 0,
        "max_clock_error_frames": 0.0,
        "max_interval_error_frames": 0.0,
        "files": [],
        "tasks": {},
    }
    for j, (p, q, v) in enumerate(zip(data, idx, videos)):
        ids = {"chunk_index": 0, "file_index": j, "video_key": cam}
        require(
            p == root / info["data_path"].format(**ids)
            and v == root / info["video_path"].format(**ids),
            "unexpected shard mapping",
        )
        rows = pq.read_table(
            p,
            columns=[
                "index",
                "frame_index",
                "episode_index",
                "timestamp",
                "task_index",
                "is_intervention",
                "next.reward",
            ],
        ).to_pylist()
        eps = pq.read_table(q).to_pylist()
        total = 0
        outcomes = Counter()
        for e in eps:
            i = stats["episodes"]
            n = e["length"]
            require(i == e["episode_index"] and n > 0, "episode id/length")
            require(
                e["dataset_from_index"] == stats["rows"] and e["dataset_to_index"] == stats["rows"] + n,
                "wrong global row bounds",
            )
            for stem in ["meta/episodes", "data", "videos/" + cam]:
                require(
                    e[stem + "/file_index"] == j and e[stem + "/chunk_index"] == 0, "file reference"
                )
            for key, offset in [("from", total), ("to", total + n)]:
                difference = abs(e[f"videos/{cam}/{key}_timestamp"] * rate - offset)
                stats["max_interval_error_frames"] = max(stats["max_interval_error_frames"], difference)
                require(difference < 0.001, "episode interval")
            block = rows[total : total + n]
            require(len(block) == n, "row count per episode")
            for f, r in enumerate(block):
                require(
                    r["index"] == stats["rows"] + f
                    and r["frame_index"] == f
                    and r["episode_index"] == i,
                    "sequence",
                )
                difference = abs(r["timestamp"] * rate - f)
                stats["max_clock_error_frames"] = max(stats["max_clock_error_frames"], difference)
                require(
                    difference < 0.001 and e["tasks"] == [labels[r["task_index"]]], "timestamp or task"
                )
            a = int(any(t["is_intervention"] for t in block))
            s = int(block[-1]["next.reward"])
            for counter in [
                outcomes,
                stats["tasks"].setdefault(str(block[0]["task_index"]), Counter()),
            ]:
                counter.update(episodes=1, assisted=a, success=s)
            stats["episodes"] += 1
            stats["rows"] += n
            total += n
        require(total == len(rows), "extra data")
        count = 0
        with av.open(str(v)) as c:
            st = c.streams.video[0]
            st.thread_count = 3
            require(st.frames == total and st.average_rate == rate, "container count/fps")
            for f in c.decode(video=0):
                require(
                    f.pts is not None and f.pts * f.time_base * rate == count, "unexpected frame time"
                )
                require((f.width, f.height) == (640, 480) and not f.is_corrupt, "invalid frame")
                count += 1
        require(count == total, "decoded count")
        stats["decoded"] += count
        stats["files"].append(dict(file_index=j, decoded=count, **outcomes))
    require(
        stats["episodes"] == info["total_episodes"] == 101
        and stats["decoded"] == info["total_frames"] == 46016,
        "incomplete study",
    )
    return stats


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
