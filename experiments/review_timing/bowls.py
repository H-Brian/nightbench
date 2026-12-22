"""Build local RGB samples from ravediamond's CC-BY-4.0 real SO-101 recordings.

Run from any directory using Python 3.12, PyArrow 22, NumPy 2.3 and PyAV 15.1
with libdav1d. Raw recordings are never written to the output directory.
"""

import csv
import hashlib
import json
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).parent
SOURCE = json.loads((HERE / "bowls-source.json").read_text())
INPUT = HERE / "cache/bowl_input"
OUTPUT = HERE / "cache/bowls"
CAM = "videos/observation.images.front_top_camera/"
MAIN = "Put the blue bowl in the pink bowl."


def valid(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    with path.open("rb") as h:
        if row["sha256"]:
            return hashlib.file_digest(h, "sha256").hexdigest() == row["sha256"]
        return (
            hashlib.sha1(f"blob {row['size']}\0".encode() + h.read()).hexdigest()
            == row["git"]
        )


def acquire(key, source=SOURCE, folder=INPUT):
    (entry,) = [v for v in source["files"] if v["path"] == key]
    path = folder / key
    if path.exists():
        if not valid(path, entry):
            raise ValueError(f"Unexpected local bytes for {key}")
        return path
    url = f"https://huggingface.co/datasets/{source['id']}/resolve/{source['revision']}/{key}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / "input"
        for retry in range(3):
            try:
                with (
                    urllib.request.urlopen(url, timeout=95) as response,
                    out.open("wb") as f,
                ):
                    while block := response.read(1024 * 1024):
                        f.write(block)
                if not valid(out, entry):
                    raise ValueError(f"Digest mismatch for {key}")
                out.rename(path)
                return path
            except OSError:
                if retry == 2:
                    raise


def metadata():
    tbl = pq.read_table(acquire("meta/episodes/chunk-000/file-000.parquet"))
    with acquire("meta/rollout_labels.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    rows = pq.read_table(acquire("data/chunk-000/file-000.parquet"))
    assert len(rows) == 41722 and len(tbl) == len(csv_rows) == 69
    assert np.array_equal(rows["index"].to_numpy(), np.arange(len(rows)))
    assert (
        np.max(
            np.abs(rows["timestamp"].to_numpy() - rows["frame_index"].to_numpy() / 30)
        )
        < 1e-5
    )
    records = []
    start = 0
    for i, (e, c) in enumerate(zip(tbl.to_pylist(), csv_rows, strict=True)):
        assert i == e["episode_index"] == int(c["episode_index"])
        for k in [
            "trial_kind",
            "policy",
            "session",
            "outcome",
            "reset_start",
            "length",
            "failure_mode",
        ]:
            assert str(e[k]) == c[k], (i, k)
        assert e["success"] == (e["outcome"] == "success")
        (task,) = e["tasks"]
        assert task == (
            "Pick up the blue bowl." if e["policy"] == "turbovla_a" else MAIN
        )
        n = e["length"]
        assert (
            e["data/chunk_index"] == e["data/file_index"] == e[CAM + "chunk_index"] == 0
        )
        assert e["dataset_from_index"] == start and e["dataset_to_index"] == start + n
        selected = rows.slice(start, n)
        assert selected["episode_index"].unique().to_pylist() == [i]
        assert selected["task_index"].unique().to_pylist() == [int(task != MAIN)]
        assert np.array_equal(selected["frame_index"].to_numpy(), np.arange(n))
        start += n
        reset = e["reset_start"]
        assert reset == -1 or 30 < reset < n
        window = n if reset == -1 else reset
        frames = [0, window // 2, window - 1]
        alt = window - 31
        file = e[CAM + "file_index"]
        offset = e[CAM + "from_timestamp"]
        assert abs(e[CAM + "to_timestamp"] - offset - n / 30) < 1e-6
        times = [offset + selected["timestamp"][j].as_py() for j in frames]
        fields = [
            "episode_index",
            "session",
            "policy",
            "trial_kind",
            "success",
            "failure_mode",
            "reset_start",
            "length",
        ]
        records.append(
            {
                **{k: e[k] for k in fields},
                "task": task,
                "frames": frames,
                "file_index": file,
                "offset_s": offset,
                "command_queries_s": times,
                "camera_pts_s": [round(t * 30) / 30 for t in times],
                "early_frame": alt,
                "early_camera_pts_s": round(
                    (offset + selected["timestamp"][alt].as_py()) * 30
                )
                / 30,
            }
        )
    assert start == len(rows) and sum(r["task"] == MAIN for r in records) == 67
    assert sum(r["success"] for r in records) == 44
    return records


def decode(
    records, file, camera=CAM, source=SOURCE, folder=INPUT, output=OUTPUT, early=True
):
    subset = [r for r in records if r["file_index"] == file]
    total, targets = 0, {}
    for e in subset:
        assert abs(e["offset_s"] - total / 30) < 1e-5
        for idx, (j, t) in enumerate(
            zip(
                e["frames"] + [e["early_frame"]],
                e["camera_pts_s"] + [e["early_camera_pts_s"]],
                strict=True,
            )
        ):
            assert total + j not in targets and (total + j) / 30 == t
            targets[total + j] = (e["episode_index"], idx)
        total += e["length"]
    path = acquire(f"{camera}chunk-000/file-{file:03d}.mp4", source, folder)
    print("Decoding", file, total, flush=True)
    frames = {}
    count = 0
    with av.open(str(path)) as video:
        (stream,) = video.streams.video
        assert stream.frames == total and stream.average_rate == 30
        stream.thread_count = 2
        for i, frame in enumerate(video.decode(stream)):
            assert frame.width == 640 and frame.height == 480
            assert (
                not frame.is_corrupt
                and frame.pts is not None
                and frame.pts * frame.time_base * 30 == i
            ), (i, frame.pts)
            if i in targets:
                img = frame.reformat(
                    width=384, height=288, format="rgb24", interpolation="BILINEAR"
                ).to_ndarray()
                frames[targets[i]] = img
            count += 1
    assert count == total and len(frames) == 4 * len(subset)
    for r in subset:
        i = r["episode_index"]
        np.save(
            output / f"{i}.npy",
            np.stack([frames[(i, j)] for j in range(3)]),
            allow_pickle=False,
        )
        if early:
            np.save(output / f"early/{i}.npy", frames[(i, 3)], allow_pickle=False)
    # Retain verified downloads under cache for the follow-up timing test.
    print("Done", file, len(subset), flush=True)


def main():
    (OUTPUT / "early").mkdir(parents=True, exist_ok=True)
    records = metadata()
    (OUTPUT / "labels.json").write_text(json.dumps(records, indent=2) + "\n")
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n: decode(records, n), range(7)))
    print("Done, 69 attempts. Exclude records with task !=", MAIN)


if __name__ == "__main__":
    main()
