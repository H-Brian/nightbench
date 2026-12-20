"""Write small local LeRobot v3 fixtures with numbered pictures and commands."""

import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

CASES = ("clean", "short", "two", "three", "equal", "pause", "parked", "spread")
CAM = "observation.images.desk"
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def capture(root, case):
    import numpy as np
    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    channel = {"dtype": "float32", "shape": (6,), "names": JOINTS}
    video = {
        "dtype": "video",
        "shape": (96, 128, 3),
        "names": ["height", "width", "channels"],
    }
    ds = LeRobotDataset.create(
        "synthetic/numbered",
        root=root,
        fps=30,
        robot_type="so_follower",
        features={
            CAM: video,
            "observation.state": channel.copy(),
            "action": channel.copy(),
        },
        streaming_encoding=True,
        encoder_threads=1,
        encoder_queue_maxsize=100,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=0, preset="ultrafast", g=4),
        video_backend="pyav",
    )
    # Injected video-only edits, not an actual recorder failure. The writer
    # computes timestamps, video spans and statistics from the resulting streams.
    enc = ds.writer._streaming_encoder
    feed = enc.feed_frame
    drop = {"short": 1, "two": 2, "three": 3, "equal": 1}.get(case, 0)
    for episode in range(2):
        for t in range(40):
            code = episode * 100 + t
            if case == "pause" and code == 30:
                code = 29
            phase = (code % 100) / 6
            a = np.array(
                [
                    code,
                    20 * np.cos(phase),
                    15 * np.sin(phase),
                    10 * np.cos(phase / 2),
                    10 * np.sin(phase / 2),
                    50 + 35 * np.cos(phase),
                ],
                dtype=np.float32,
            )
            state = a - np.float32(0.5)
            if case == "parked":
                state[4] = np.float32(20.1)
            # Same numbered bars as the video_boundary experiment.
            bars = np.unpackbits(np.uint8([code])).repeat(16) * 210 + 20
            image = np.tile(bars[None, :, None], (96, 1, 3))

            def emit(key, frame, marker=code):
                if 6 <= marker < 6 + drop:
                    return
                feed(key, frame)
                if case == "equal" and marker == 30:
                    feed(key, frame)

            with patch.object(enc, "feed_frame", emit):
                ds.add_frame(
                    {
                        CAM: image,
                        "action": a,
                        "observation.state": state,
                        "task": "Follow the numbered pattern",
                    }
                )
        ds.save_episode()
    ds.finalize()


def build(root):
    import numpy as np

    root.mkdir(parents=True, exist_ok=False)
    for case in CASES[:-1]:
        capture(root / case, case)
    # Same readings, only the global saved spread changes.
    shutil.copytree(root / "parked", root / "spread")
    for case in ("parked", "spread"):
        path = root / case / "meta/stats.json"
        stats = json.loads(path.read_text())
        values = np.full(80, 20.1, dtype=np.float32)
        sd = float(values.std(dtype=np.float32))
        assert sd > 0
        stats["observation.state"]["std"][4] = sd if case == "spread" else 0.0
        path.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
