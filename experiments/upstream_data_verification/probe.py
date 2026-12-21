"""CPU-only integration tests. No downloads or hardware; numbered synthetic pictures."""
import argparse
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from torch.utils.data import DataLoader
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets import video_utils
from lerobot.datasets.dataset_tools import delete_episodes

FPS = 30
CAMS = ("observation.images.top", "observation.images.wrist")


def image(code):
    bits = np.unpackbits(np.array([code], dtype=np.uint8))
    bars = bits.repeat(16) * 210 + 20
    return np.tile(bars[None, :, None], (64, 1, 3))


def marker(frame):
    values = frame[0, 32, 8::16].numpy()
    assert len(values) == 8 and np.min(np.abs(values - 0.5)) > 0.25
    return int.from_bytes(np.packbits(values > 0.5).tobytes(), "big")


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise RuntimeError("Timed out waiting for synthetic encoder")
        time.sleep(0.002)


def record(root, *, drops=0, separate=False):
    """Force actual queue overflow on one camera in episode A; no metadata edits."""
    q_ready = threading.Event()
    release = threading.Event()
    init = video_utils._CameraEncoderThread.__init__
    active = True

    def hooked_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if drops and active and CAMS[0] in str(self.video_path):
            get = self.frame_queue.get
            first = True

            def gated_get(*a, **kw):
                nonlocal first
                result = get(*a, **kw)
                if first:
                    first = False
                    q_ready.set()
                    if not release.wait(30):
                        raise RuntimeError("Test gate timed out")
                return result

            self.frame_queue.get = gated_get

    features = {
        "action": {"dtype": "float32", "shape": (1,), "names": ["id"]},
        **{k: {"dtype": "video", "shape": (64, 128, 3),
               "names": ["height", "width", "channels"]} for k in CAMS},
    }
    ds = LeRobotDataset.create(
        "synthetic/" + root.name, root=root, fps=FPS, features=features,
        robot_type="synthetic", streaming_encoding=True, encoder_threads=1,
        encoder_queue_maxsize=30, rgb_encoder=RGBEncoderConfig(
            vcodec="h264", crf=0, preset="ultrafast", g=4
        ), video_backend="pyav", video_files_size_in_mb=0.000001 if separate else None,
    )
    try:
        with patch.object(video_utils._CameraEncoderThread, "__init__", hooked_init):
            for ep, start in enumerate((0, 100)):
                active = ep == 0
                for i in range(40):
                    code = start + i
                    ds.add_frame({
                        "action": np.array([code], dtype=np.float32),
                        "task": "Numbered synthetic pictures",
                        **{k: image(code + 112*j) for j,k in enumerate(CAMS)},
                    })
                    encoder = ds.writer._streaming_encoder
                    if drops and ep == 0 and i == 0:
                        assert q_ready.wait(10)
                    if drops and ep == 0 and i == 30 + drops:
                        assert encoder._dropped_frames[CAMS[0]] == drops
                        release.set()
                    for camera, q in encoder._frame_queues.items():
                        if camera == CAMS[0] and drops and ep == 0 and not release.is_set():
                            continue
                        wait_for(q.empty)
                ds.save_episode()
    finally:
        release.set()
        ds.finalize()
    return root


def edit_interval(root, camera, ep, updates):
    path = next((root / "meta/episodes").rglob("*.parquet"))
    table = pq.read_table(path)
    for key, value in updates.items():
        field = f"videos/{camera}/{key}"
        vals = table[field].to_pylist()
        vals[ep] = value
        i = table.schema.get_field_index(field)
        table = table.set_column(i, field, pa.array(vals, type=table.schema.field(i).type))
    pq.write_table(table, path)


def video_info(root):
    result = {}
    for camera in CAMS:
        result[camera] = []
        for path in sorted((root / "videos" / camera).rglob("*.mp4")):
            with av.open(str(path)) as c:
                frames = list(c.decode(video=0))
            result[camera].append({
                "count": len(frames),
                "first_pts_s": float(frames[0].pts * frames[0].time_base),
                "last_pts_s": float(frames[-1].pts * frames[-1].time_base),
            })
    return result


def open_dataset(root, selection, delta=True):
    return LeRobotDataset(
        "synthetic/" + root.name, root=root, episodes=selection,
        delta_timestamps={k: [-1/FPS, 0, 1/FPS] for k in ("action", *CAMS)}
        if delta else None, video_backend="pyav", tolerance_s=1e-4,
    )


def scan(root, selection):
    try:
        ds = open_dataset(root, selection)
    except Exception as exc:
        return {"load_rejected": type(exc).__name__, "message": str(exc)}
    # Use actual DataLoader, separately for each row to localize read exceptions.
    out = {"rows": len(ds), "wrong": {}, "errors": {}, "correct": 0}
    for idx in range(len(ds)):
        try:
            batch = next(iter(DataLoader(ds, batch_size=1, sampler=[idx], num_workers=0)))
        except Exception as exc:
            out["errors"][str(idx)] = type(exc).__name__
            continue
        action = [int(i) for i in batch["action"][0].reshape(-1).tolist()]
        views = [[marker(frame)-112*j for frame in batch[k][0]]
                 for j,k in enumerate(CAMS)]
        if any(v != action for v in views):
            out["wrong"][str(idx)] = {
                "actions": action, "images": dict(zip(CAMS, views)),
                "padding": {k: batch["pad.time." + k][0].tolist() for k in CAMS},
            }
        else:
            out["correct"] += 1
    return out


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, drops, separate in [
        ("clean_shared", 0, False), ("one_drop_shared", 1, False),
        ("two_drop_shared", 2, False), ("one_drop_separate", 1, True),
        ("clean_separate", 0, True),
    ]:
        path = root / name
        if not path.exists():
            record(path, drops=drops, separate=separate)
        entry = {"video": video_info(path)}
        entry["A"] = scan(path, [0])
        entry["B"] = scan(path, [1])
        entry["both"] = scan(path, None)
        results[name] = entry
    # Compatibility: a complete separate clip's end is its last PTS, not the exclusive stop.
    import shutil
    path = root / "inclusive_separate"
    if not path.exists():
        shutil.copytree(root / "clean_separate", path)
        edit_interval(path, CAMS[0], 0, {"to_timestamp": 39/FPS})
    results["inclusive_separate"] = {"A": scan(path, [0]), "B": scan(path, [1])}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fixtures", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    args.result.write_text(json.dumps(run(args.fixtures), indent=2) + "\n")
