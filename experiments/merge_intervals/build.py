"""Generate two distinct, synthetic LeRobot recordings and merge copies in both orders."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import dataset_tools as tools
from lerobot.datasets.lerobot_dataset import LeRobotDataset

VIEWS = ["observation.images.top", "observation.images.wrist"]
JOINTS = [
    k + ".pos"
    for k in [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
]
FPS = 30


def capture(path, starts, with_error=False, lengths=None, repeat=False, gop=4):
    bits = 16 if lengths else 8
    channel = dict(dtype="float32", shape=(6,), names=JOINTS)
    video = dict(
        dtype="video", shape=(96, bits * 16, 3), names=["height", "width", "channels"]
    )
    ds = LeRobotDataset.create(
        "synthetic/" + path.name,
        root=path,
        fps=FPS,
        robot_type="so_follower",
        features={
            **{k: video.copy() for k in VIEWS},
            "observation.state": channel.copy(),
            "action": channel.copy(),
        },
        streaming_encoding=True,
        encoder_threads=1,
        encoder_queue_maxsize=100 if bits == 8 else 1024,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=0, preset="ultrafast", g=gop),
        video_backend="pyav",
    )
    for start, length in zip(starts, lengths or [24] * len(starts), strict=True):
        for t in range(length):
            code = start + t
            a = np.array(
                [
                    code,
                    20 * np.cos(code / 6),
                    15 * np.sin(code / 6),
                    10 * np.cos(code / 12),
                    10 * np.sin(code / 12),
                    50 + 30 * np.cos(code / 7),
                ],
                dtype=np.float32,
            )
            frame = {
                "action": a,
                "observation.state": a - np.float32(0.5),
                "task": "Follow the numbered pattern",
            }
            for camera, key in enumerate(VIEWS):
                # Intentional picture permutation only in the negative control.
                marker = (
                    23 - code
                    if with_error and camera == 1 and 8 <= code <= 15
                    else code
                )
                if repeat and camera == 1 and code == 12:
                    marker = 11
                word = marker + camera * (1 << (bits - 1))
                bars = (
                    np.unpackbits(
                        np.frombuffer(word.to_bytes(bits // 8, "big"), dtype=np.uint8)
                    ).repeat(16)
                    * 210
                    + 20
                )
                frame[key] = np.tile(bars[None, :, None], (96, 1, 3))
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()


def track(path, cam):
    files = list((path / "videos" / VIEWS[cam]).rglob("*.mp4"))
    assert len(files) == 1
    return files[0]


def change_clock(src, dst, clock):
    """Change only the top camera's tick units. Keep durations and frame content."""
    shutil.copytree(src, dst)
    infile = track(src, 0)
    outfile = track(dst, 0)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(infile),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-video_track_timescale",
            str(clock),
            str(outfile),
        ],
        check=True,
    )


def read(p, backend="pyav"):
    return LeRobotDataset(
        "synthetic/" + p.name, root=p, video_backend=backend, tolerance_s=1e-4
    )


def module_digests():
    root = Path(tools.__file__).parent
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.glob("*.py"))
        if p.name
        in [
            "aggregate.py",
            "dataset_tools.py",
            "video_utils.py",
            "dataset_reader.py",
            "lerobot_dataset.py",
        ]
    }
