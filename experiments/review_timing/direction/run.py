"""Run as python -m direction.run from the folder containing encoders and direction."""

import hashlib
import json
from collections import Counter

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from encoders import Encoder

from .fetch import HERE, verify

TASKS = [
    "Move the orange cup from right to left",
    "Move the orange cup from left to right",
]
POSITIONS = ["an orange cup on the left", "an orange cup on the right"]


def selection():
    meta = pq.read_table(verify("usc_koch/metadata.parquet")).to_pylist()
    entries = [
        x
        for line in verify("benchmark.jsonl").read_text().splitlines()
        if (x := json.loads(line))["source"] == "robometer/rbm-1m-ood"
        and x["group"] == "usc_koch"
        and x["task"] in TASKS
    ]
    reference = {x["episode"]: x for x in entries}
    assert len(reference) == len(entries) == 20
    subset = []
    for i, r in enumerate(meta):
        if r["task"] not in TASKS:
            continue
        assert r["is_robot"] == "true" and r["data_source"] == "usc_koch"
        assert r["video_file_name"] == f"usc_koch/video_{i:06}.mp4"
        assert r["language_instruction"] == r["task"]
        if r["quality_label"] != "suboptimal":
            e = reference.pop(r["id"])
            assert e["label"] == r["quality_label"] and e["task"] == r["task"]
            assert e["scored"]
        subset.append((i, r))
    assert not reference and len({x["id"] for i, x in subset}) == len(subset) == 30
    counts = Counter((x["task"], x["quality_label"]) for i, x in subset)
    assert len(counts) == 6 and set(counts.values()) == {5}
    return subset


def endpoints(row):
    path = verify(row["video_file_name"])
    with av.open(str(path)) as video:
        (stream,) = video.streams.video
        stream.thread_count = 1
        frames = []
        digest = hashlib.sha256()
        for frame in video.decode(stream):
            image = frame.to_ndarray(format="rgb24")
            assert not frame.is_corrupt and image.shape == (240, 320, 3)
            digest.update(image.tobytes())
            frames.append(image)
        assert len(frames) == stream.frames and len(frames) > 1
        return frames[0], frames[-1], len(frames), digest.digest()


def locate(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (4, 110, 75), (21, 255, 255))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n == 1:
        return None, 0
    i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    area = float(stats[i, cv2.CC_STAT_AREA] / mask.size)
    return (float(centers[i, 0] / mask.shape[1]) if area >= 0.002 else None), area


def sign(delta, threshold):
    if delta is None or abs(delta) < threshold:
        return 0
    return int(np.sign(delta))


def rules(a, b):
    x, u = locate(a)
    y, v = locate(b)
    d = None if x is None or y is None or max(u, v) > 4 * min(u, v) else y - x
    before = 0 if x is None else sign(0.5 - x, 0)
    return (
        before,
        sign(d, 0.12),
        {"start": x, "end": y, "start_area": u, "end_area": v, "dx": d},
    )


def summarize(rows):
    out = {}
    for label in ("success", "failure", "suboptimal"):
        group = [r for r in rows if r["label"] == label]
        out[label] = {}
        for k in rows[0]["predictions"]:
            matches = Counter(r["direction"] * r["predictions"][k] for r in group)
            out[label][k] = {
                "agrees": matches[1],
                "opposes": matches[-1],
                "abstains": matches[0],
            }
    return out


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    rows, images, seen = [], [], set()
    for i, r in selection():
        start, end, n, h = endpoints(r)
        assert h not in seen
        seen.add(h)
        before, motion, features = rules(start, end)
        rows.append(
            dict(
                video=i,
                label=r["quality_label"],
                frames=n,
                features=features,
                direction=1 if r["task"] == TASKS[1] else -1,
                predictions={"opening": before, "motion": motion},
            )
        )
        images.extend([start, end])
    model = Encoder("tinyclip")
    text = model.text(TASKS + POSITIONS)
    cosine = (model.images(images) @ text.T).reshape(len(rows), 2, 4)
    for r, scores in zip(rows, cosine):
        ending = scores[1, 1] - scores[1, 0]
        delta = (scores[1, 3] - scores[1, 2]) - (scores[0, 3] - scores[0, 2])
        clip = sign(delta, 0.002)
        p = r["predictions"]
        p.update(
            tinyclip_end=sign(ending, 0),
            tinyclip_change=clip,
            agree_only=clip if clip == p["motion"] else 0,
        )
        r["features"].update(
            text_preference=float(ending), preference_change=float(delta)
        )
    result = summarize(rows)
    for name, data in [("scores", rows), ("results", result)]:
        (HERE / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(result)


if __name__ == "__main__":
    main()
