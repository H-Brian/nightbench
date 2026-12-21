"""Local holdout reproduction. Keep public recording and inputs intact."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import av
import pyarrow.parquet as pq
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import dataset_tools as tools
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).resolve().parent
CAM = ("observation.images.front", "observation.images.wrist")
GROUPS = {"s8": (8, 16), "s16": (16, 25)}


def validate(source):
    files = json.loads((HERE / "recording.json").read_text())["files"]
    for name, (size, h) in files.items():
        path = source / name
        assert path.stat().st_size == size
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h


def open_ds(path, backend="pyav"):
    ds = LeRobotDataset(
        "local/review",
        root=path,
        video_backend=backend,
        return_uint8=True,
        tolerance_s=0.0001,
    )
    assert ds.reader._video_backend == backend
    return ds


def digest():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(tools.__file__).parent.glob("*.py"))
        if p.name
        in [
            "dataset_tools.py",
            "dataset_reader.py",
            "video_utils.py",
            "aggregate.py",
            "lerobot_dataset.py",
        ]
    }


def headers(path):
    result = {}
    for view in CAM:
        files = list((path / "videos" / view).rglob("*.mp4"))
        assert len(files) == 1
        with av.open(str(files[0])) as container:
            s = container.streams.video[0]
            result[view] = str(s.time_base)
    return result


def gen(src, out, first, stop):
    validate(src)
    assert version("lerobot") == "0.7.1"
    out.mkdir(exist_ok=False)
    original = open_ds(src)
    meta = json.loads((src / "meta/info.json").read_text())
    table = pq.read_table(
        next((src / "meta/episodes").rglob("*.parquet")),
        columns=["episode_index", "dataset_from_index", "dataset_to_index"],
    ).to_pylist()
    assert [r["episode_index"] for r in table] == list(range(25))
    start, cut, end = (
        table[first]["dataset_from_index"],
        table[first]["dataset_to_index"],
        table[stop - 1]["dataset_to_index"],
    )
    features = {}
    for k in ["action", "observation.state", *CAM[::-1]]:
        f = meta["features"][k]
        features[k] = {
            "names": f["names"],
            "shape": tuple(f["shape"]),
            "dtype": f["dtype"],
        }
    a = LeRobotDataset.create(
        "local/copy",
        root=out / "a",
        fps=30,
        robot_type=meta["robot_type"],
        features=features,
        streaming_encoding=True,
        encoder_threads=1,
        encoder_queue_maxsize=96,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=30, g=2),
        video_backend="pyav",
    )
    for i in range(start, cut):
        x = original[i]
        assert x["episode_index"].item() == first
        a.add_frame(
            {
                "task": x["task"],
                "action": x["action"].numpy(),
                "observation.state": x["observation.state"].numpy(),
                **{k: x[k].permute(1, 2, 0).contiguous().numpy() for k in CAM},
            }
        )
    a.save_episode()
    a.finalize()
    for name, keep in [("b", set(range(first + 1, stop))), ("same", {first})]:
        tools.delete_episodes(
            open_ds(src),
            sorted(set(range(25)) - keep),
            output_dir=out / name,
            repo_id="local/" + name,
        )
    rec = {
        "episodes": [first, stop - 1],
        "source_offset": start,
        "boundary": cut - start,
        "total": end - start,
        "clocks": {k: headers(out / k) for k in ["a", "b", "same"]},
        "files": digest(),
        "versions": {
            k: version(k)
            for k in [
                "lerobot",
                "torch",
                "torchcodec",
                "torchvision",
                "av",
                "numpy",
                "datasets",
                "pyarrow",
                "duckdb",
            ]
        },
        "libavformat": list(av.library_versions["libavformat"]),
    }
    (out / "inputs.json").write_text(json.dumps(rec, indent=2))
    validate(src)


def merge(out, label):
    inputs = json.loads((out / "inputs.json").read_text())
    if label == "release":
        assert digest() == inputs["files"]
        cases = {
            "join": ("a", "b", True),
            "reverse": ("b", "a", True),
            "separate": ("a", "b", False),
            "reverse_separate": ("b", "a", False),
            "equal": ("same", "b", True),
            "equal_reverse": ("b", "same", True),
        }
    else:
        files = json.loads((HERE / "sources.json").read_text())["snapshots"][label][
            "file_sha256"
        ]
        assert Path(tools.__file__).resolve().parents[3].name == label
        for k, h in digest().items():
            assert files["src/lerobot/datasets/" + k] == h
        cases = {label: ("a", "b", True), label + "_reverse": ("b", "a", True)}
    results = {}
    for case, (left, right, pack) in cases.items():
        plan = {
            "left": left,
            "right": right,
            "pack": pack,
            "clock_a": inputs["clocks"][left],
            "clock_b": inputs["clocks"][right],
        }
        sets = [open_ds(out / k) for k in [left, right]]
        plan.update(boundary=len(sets[0]), n=sum(map(len, sets)))
        assert plan["n"] == inputs["total"]
        try:
            tools.merge_datasets(
                sets, "local/" + case, output_dir=out / case, concatenate_videos=pack
            )
        except Exception as e:
            plan["error"] = type(e).__name__
            plan["errno"] = getattr(e, "errno", None)
        print(case, plan.get("error", "merged"), flush=True)
        results[case] = plan
    (out / (label + ".json")).write_text(
        json.dumps({"cases": results, "files": digest()}, indent=2)
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    src = Path(sys.argv[1]).resolve()
    folder = Path(sys.argv[2]).resolve()
    group, label = sys.argv[3:5]
    if label == "release":
        gen(src, folder / group, *GROUPS[group])
    merge(folder / group, label)
