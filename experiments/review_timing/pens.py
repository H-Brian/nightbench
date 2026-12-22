"""Second scene. Real SO-101 wrist camera, MIT license, TakuyaHiraoka.

A Python 3.12 run requires bowls.py and both source manifests. Exclude
human-corrected attempts and the different toy task before scoring.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from bowls import acquire, decode

HERE = Path(__file__).parent
SOURCE = json.loads((HERE / "pens-source.json").read_text())
INPUT = HERE / "cache/pens_input"
OUT = HERE / "cache/pens"
CAM = "videos/observation.images.wrist/"
MAIN = "Pick a pen."


def metadata():
    records = []
    index = 0
    for j in range(12):
        data = pq.read_table(
            acquire(f"data/chunk-000/file-{j:03d}.parquet", SOURCE, INPUT)
        )
        es = pq.read_table(
            acquire(f"meta/episodes/chunk-000/file-{j:03d}.parquet", SOURCE, INPUT)
        )
        assert np.array_equal(
            np.arange(index, index + len(data)), data["index"].to_numpy()
        )
        assert (
            np.max(
                np.abs(
                    data["timestamp"].to_numpy() - data["frame_index"].to_numpy() / 30
                )
            )
            < 1e-5
        )
        begin = 0
        for e in es.to_pylist():
            n = e["length"]
            i = e["episode_index"]
            assert i == len(records) and n > 31
            assert e[CAM + "chunk_index"] == e["data/chunk_index"] == 0
            assert j == e[CAM + "file_index"] == e["data/file_index"]
            assert (
                index + begin == e["dataset_from_index"]
                and index + begin + n == e["dataset_to_index"]
            )
            t = data.slice(begin, n)
            assert t["episode_index"].unique().to_pylist() == [i]
            assert np.array_equal(t["frame_index"].to_numpy(), np.arange(n))
            (task,) = e["tasks"]
            assert task in [MAIN, "Pick Chikawa toy."]
            assert t["task_index"].unique().to_pylist() == [int(task != MAIN)]
            inter = t["is_intervention"].to_numpy()
            assert np.isin(inter, [0, 1]).all()
            done = t["next.done"].to_numpy()
            reward = t["next.reward"].to_numpy()
            assert done[-1] == 1 and np.all(done[:-1] == 0)
            assert reward[-1] in (0, 1) and np.all(reward[:-1] == 0)
            assert abs(e[CAM + "from_timestamp"] - begin / 30) < 1e-5
            assert abs(e[CAM + "to_timestamp"] - (begin + n) / 30) < 1e-5
            frames = [0, n // 2, n - 1]
            times = [
                e[CAM + "from_timestamp"] + t["timestamp"][k].as_py() for k in frames
            ]
            records.append(
                dict(
                    episode_index=i,
                    task=task,
                    file_index=j,
                    session=f"file-{j:03d}",
                    policy="ACT",
                    trial_kind="intervention" if inter.any() else "autonomous",
                    success=bool(reward[-1]),
                    intervention=bool(inter.any()),
                    failure_mode="",
                    reset_start=-1,
                    length=n,
                    frames=frames,
                    offset_s=e[CAM + "from_timestamp"],
                    camera_pts_s=[(begin + k) / 30 for k in frames],
                    command_queries_s=times,
                    early_frame=n - 31,
                    early_camera_pts_s=(begin + n - 31) / 30,
                )
            )
            begin += n
        assert begin == len(data)
        index += begin
    assert index == 46016 and len(records) == 101
    keep = [r for r in records if r["task"] == MAIN and not r["intervention"]]
    assert len(keep) == 88 and sum(r["success"] for r in keep) == 44
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = metadata()
    (OUT / "labels.json").write_text(json.dumps(records, indent=2) + "\n")
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                lambda j: decode(records, j, CAM, SOURCE, INPUT, OUT, False), range(12)
            )
        )
    print(
        "Done. Score only the 88 unassisted pen attempts. Session is a file group, not a verified recording session."
    )


if __name__ == "__main__":
    main()
