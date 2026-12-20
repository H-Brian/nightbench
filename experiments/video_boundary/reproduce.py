"""CPU-only, synthetic, temporary LeRobot capture. Never operates a robot."""

import hashlib
import json
import sys
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import av
import lerobot
import numpy as np
import pyarrow.parquet as pq
import torch
from boundary import inspect as review
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.compute_stats import RunningQuantileStats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import FrameTimestampError

KEY = "observation.images.desk"
ID = "synthetic/episode-boundaries"
N = 40
FPS = 30
CASES = {
    "clean5": (5, None),
    "early": (5, 0),
    "tail": (38, 0),
    "last_file": (5, 1),
    "clean30": (30, None),
    "buffer30": (30, 0),
}


def picture(code):
    # Eight vertical bars, decoded from the central region of each stripe.
    return np.repeat(
        np.tile(np.unpackbits(np.uint8([code])) * 210 + 20, (96, 1, 1)).reshape(96, 8),
        16,
        axis=1,
    )[:, :, None].repeat(3, axis=2)


def read_code(rgb):
    bars = np.asarray(rgb)[32:64, :, 0].reshape(32, 8, 16)[:, :, 4:12].mean((0, 2))
    if min(abs(bars - 127)) < 60:
        raise ValueError("ambiguous marker")
    return int(np.packbits(bars > 127)[0])


def capture(folder, capacity, stall):
    features = {
        KEY: {
            "dtype": "video",
            "shape": (96, 128, 3),
            "names": ["height", "width", "channels"],
        },
        "action": {"dtype": "float32", "shape": (1,), "names": ["target_id"]},
    }
    data = LeRobotDataset.create(
        ID,
        root=folder,
        features=features,
        fps=FPS,
        streaming_encoding=True,
        encoder_threads=1,
        encoder_queue_maxsize=capacity,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=20, preset="ultrafast", g=4),
        video_backend="pyav",
    )
    original = RunningQuantileStats.update
    for ep in (0, 1):
        started = threading.Event()
        resume = threading.Event()

        def slow(self, batch):
            if (
                threading.current_thread() is not threading.main_thread()
                and not started.is_set()
            ):
                started.set()
                if not resume.wait(15):
                    raise TimeoutError("fixture timed out")
            return original(self, batch)

        # Pause the worker after it takes the first picture. The real enqueue
        # timeout fires when another picture arrives after the buffer fills.
        with patch.object(RunningQuantileStats, "update", slow):
            try:
                for t in range(N):
                    i = 100 * ep + t
                    data.add_frame(
                        {
                            KEY: picture(i),
                            "action": np.array([i], dtype=np.float32),
                            "task": "match the number",
                        }
                    )
                    if t == 0:
                        if not started.wait(15):
                            raise TimeoutError("worker did not start")
                        if stall != ep:
                            resume.set()
                    if t == capacity + 1:
                        resume.set()
            finally:
                resume.set()
        data.save_episode()
    data.finalize()


def inspect(folder, capacity, stall):
    (mp4,) = folder.joinpath("videos").rglob("*.mp4")
    ids = []
    with av.open(str(mp4)) as c:
        for k, f in enumerate(c.decode(video=0)):
            assert abs(float(f.time) * FPS - k) < 0.0001
            ids.append(read_code(f.to_ndarray(format="rgb24")))
    rows = []
    for p in sorted((folder / "data").rglob("*.parquet")):
        rows += (
            pq.ParquetFile(p)
            .read(columns=["episode_index", "frame_index", "timestamp", "action"])
            .to_pylist()
        )
    expected = [e * 100 + t for e in (0, 1) for t in range(N)]
    assert len(rows) == len(expected)
    for k, r in enumerate(rows):
        assert (r["episode_index"], r["frame_index"]) == divmod(k, N)
        assert (
            np.asarray(r["action"]).item() == expected[k]
            and abs(r["timestamp"] * FPS - k % N) < 0.0001
        )
    if stall is not None:
        expected.remove(stall * 100 + capacity + 1)
    assert ids == expected, "Unexpected capture loss. Retry on an idle CPU."
    (p,) = (folder / "meta" / "episodes").rglob("*.parquet")
    meta = pq.ParquetFile(p).read().to_pylist()
    endpoints = [
        [
            round(e["videos/" + KEY + "/" + s + "_timestamp"] * FPS)
            for s in ("from", "to")
        ]
        for e in meta
    ]
    assert endpoints == [[0, ids.index(100)], [ids.index(100), len(ids)]]
    return dict(
        video_ids=ids,
        action_ids=[int(np.asarray(r["action"]).item()) for r in rows],
        spans=endpoints,
        review=review(folder),
    )


def load(folder, ep, backend):
    ds = LeRobotDataset(ID, root=folder, episodes=[ep], video_backend=backend)
    assert len(ds) == N

    # One batch from just the selected recording, with actual DataLoader collation.
    def batch(ix):
        b = next(
            iter(torch.utils.data.DataLoader(ds, batch_sampler=[ix], num_workers=0))
        )
        assert b["action"].flatten().tolist() == [100 * ep + j for j in ix]
        return [read_code(x.permute(1, 2, 0).numpy() * 255) for x in b[KEY]]

    try:
        return batch(list(range(N)))
    except (IndexError, FrameTimestampError) as err:
        first = batch(list(range(N - 1)))
        try:
            batch([N - 1])
        except (IndexError, FrameTimestampError) as last:
            assert type(err) == type(last)
            return first + [type(last).__name__]
        raise


def main(out):
    torch.set_num_threads(1)
    assert version("lerobot") == "0.7.1"
    pins = json.loads(Path(__file__).with_name("sources.json").read_text())
    for p, d in pins["files"].items():
        assert (
            hashlib.sha256((Path(lerobot.__file__).parent / p).read_bytes()).hexdigest()
            == d
        )
    results = {}
    for name, (q, ep) in CASES.items():
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "local"
            capture(folder, q, ep)
            r = inspect(folder, q, ep)
            for backend in ["pyav", "torchcodec"]:
                r[backend] = [load(folder, e, backend) for e in (0, 1)]
                print(
                    name, backend, r["spans"], [a[-1] for a in r[backend]], flush=True
                )
            results[name] = r
    out.write_text(json.dumps(results, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
