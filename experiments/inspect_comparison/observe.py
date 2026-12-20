"""Check pictures against numeric markers, independently of any linter."""

import json

from fixtures import CAM


def observe(root):
    import av
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def marker(rgb):
        bars = rgb[48, 8::16, 0].astype(float)
        assert len(bars) == 8 and min(abs(bars - 127)) > 60
        return int(np.packbits(bars > 127)[0])

    (path,) = root.glob("videos/**/*.mp4")
    ids, repeats, previous = [], [], None
    with av.open(str(path)) as video:
        for n, frame in enumerate(video.decode(video=0)):
            assert abs(float(frame.time) * 30 - n) < 1e-4
            rgb = frame.to_ndarray(format="rgb24")
            if previous is not None and np.array_equal(previous, rgb):
                repeats.append(n)
            previous = rgb
            ids.append(marker(rgb))

    (data,) = root.glob("data/**/*.parquet")
    rows = pq.read_table(data)
    states = np.array(rows["observation.state"].to_pylist())
    expected = [a[0] for a in rows["action"].to_pylist()]
    assert len(expected) == 80 and states.shape == (80, 6)
    assert ids[-40:] == expected[40:] == list(range(100, 140))

    # Ask LeRobot for A alone. The lookup can return a picture from B.
    ds = LeRobotDataset(
        "synthetic/numbered", root=root, episodes=[0], video_backend="pyav"
    )
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=40)))
    pictures = (batch[CAM].permute(0, 2, 3, 1) * 255).round().byte().numpy()
    observed = list(map(marker, pictures))
    assert batch["action"][:, 0].tolist() == expected[:40] and observed == ids[:40]
    wrong = [t for t in range(40) if expected[t] != observed[t]]
    stats = json.loads((root / "meta/stats.json").read_text())
    return {
        "frames": len(ids),
        "repeated_rgb_at": repeats,
        "wrong": len(wrong),
        "first_wrong": min(wrong, default=None),
        "last_wrong": max(wrong, default=None),
        "last_picture": observed[-1],
        "constant": bool(np.ptp(states[:, 4]) == 0),
        "saved_std": stats["observation.state"]["std"][4],
    }
