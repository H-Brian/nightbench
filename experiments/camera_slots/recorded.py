"""Read ten aligned two-view examples. File names and positions come from episode metadata."""

from fractions import Fraction
import json

TASK = "Pick up the cube and place it in the box"
EPISODES = (37, 39, 42, 45, 47)
PERCENTAGES = (20, 65)
VIEWS = ("observation.images.top_cam", "observation.images.gripper_cam")
JOINTS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]
FPS = 30
LENGTHS = {37: 1084, 39: 874, 42: 1089, 45: 862, 47: 1119}


def plan():
    for ep in EPISODES:
        for pct in PERCENTAGES:
            yield ep, LENGTHS[ep] * pct // 100, ep * 1000 + pct


def frame_for(meta, key, index):
    if key not in VIEWS or not 0 <= index < meta["length"]:
        raise ValueError("Bad view or frame")
    prefix = f"videos/{key}/"
    group, part = (meta[prefix + name + "_index"] for name in ("chunk", "file"))
    start, end = (meta[prefix + name + "_timestamp"] * FPS for name in ("from", "to"))
    if abs(start - round(start)) > 1e-6 or abs(end - start - meta["length"]) > 1e-6:
        raise ValueError("Unaligned episode metadata")
    return f"{prefix}chunk-{group:03d}/file-{part:03d}.mp4", round(start) + index


def rgb(path, position):
    import av

    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        pts = Fraction(position, FPS) / stream.time_base
        assert pts.denominator == 1 and stream.average_rate == FPS
        video.seek(int(pts), stream=stream, backward=True)
        for frame in video.decode(stream):
            if frame.pts is not None and frame.pts >= pts:
                if frame.pts != pts:
                    break
                result = frame.to_ndarray(format="rgb24")
                assert result.shape == (480, 640, 3)
                return result
    raise ValueError(f"Missing timestamp for frame {position}")


def samples(root):
    import duckdb
    import numpy as np

    info = json.loads((root / "meta/info.json").read_bytes())
    ds = json.loads((root / "train_config.json").read_bytes())["dataset"]
    assert (
        tuple(sorted(ds["val_episodes"])) == EPISODES
        and ds["repo_id"] == "aakashv100/so101-pick-place-random-trimmed"
    )
    assert info["robot_type"] == "so_follower" and info["fps"] == FPS
    for k in ("action", "observation.state"):
        assert info["features"][k]["names"] == JOINTS
    assert set(k for k, v in info["features"].items() if v["dtype"] == "video") == set(
        VIEWS
    )
    with duckdb.connect(config={"threads": 1}) as db:
        assert db.execute(
            "select task_index, task from read_parquet(?)",
            [str(root / "meta/tasks.parquet")],
        ).fetchall() == [(0, TASK)]
        file = str(root / "meta/episodes/chunk-000/file-000.parquet")
        for ep, f, seed in plan():
            cursor = db.execute(
                "select * from read_parquet(?) where episode_index=?", [file, ep]
            )
            (row,) = cursor.fetchall()
            meta = dict(zip([c[0] for c in cursor.description], row, strict=True))
            assert meta["length"] == LENGTHS[ep] and meta["tasks"] == [TASK]
            assert meta["data/chunk_index"] == meta["data/file_index"] == 0
            frames = db.execute(
                'select frame_index, "index", timestamp, task_index, "observation.state", action from read_parquet(?) where episode_index=? and frame_index>=? and frame_index<? order by frame_index',
                [str(root / "data/chunk-000/file-000.parquet"), ep, f, f + 50],
            ).fetchall()
            assert len(frames) == 50 and f + 50 <= meta["length"]
            for i, (index, g, t, task, _, _) in enumerate(frames):
                assert (
                    index == f + i
                    and g == meta["dataset_from_index"] + index
                    and abs(t - index / FPS) < 1e-5
                    and task == 0
                )
            state = np.asarray(frames[0][4], dtype=np.float32)
            actions = np.asarray([r[5] for r in frames], dtype=np.float32)
            assert actions.shape == (50, 6) and np.isfinite(actions).all()
            images = []
            for key in VIEWS:
                name, pos = frame_for(meta, key, f)
                images.append(rgb(root / name, pos))
            yield (ep, f, seed), (state, *images), actions
