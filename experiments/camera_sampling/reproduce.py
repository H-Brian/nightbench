"""Re-run the experiment on pinned public recordings. Writes a new CSV or checks the saved one."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import av
import duckdb

from inspect_pair import SIZES, grid, motion
from recount import FIELDS, FPS, HERE, already_reversed, artificial_swaps, episodes, windows
from sources import stage

CAMERAS = {"eraser": ("wrist", "front"), "lift": ("wrist", "third_person"), "box": ("wrist", "top")}


def metadata(path, i):
    rows = duckdb.read_parquet(str(path)).filter(f"episode_index={i}")
    values = rows.fetchall()
    if len(values) != 1:
        raise ValueError(f"Missing or ambiguous episode {i}")
    return dict(zip(rows.columns, values[0], strict=True))


def frame_number(seconds, fps):
    raw = seconds * fps
    if abs(raw - round(raw)) >= .01:
        raise ValueError("Video time is off the frame grid")
    return round(raw)


def read_frames(path, start, wanted, fps):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        if stream.average_rate != fps:
            raise ValueError("Unexpected frame rate")
        ticks = {Fraction(start + i, fps) / stream.time_base: i for i in wanted}
        if any(t.denominator != 1 for t in ticks):
            raise ValueError("Cannot represent a requested timestamp exactly")
        video.seek(int(min(ticks)), stream=stream)
        images = {}
        for frame in video.decode(stream):
            if frame.pts in ticks:
                if (frame.width, frame.height) != (640, 480):
                    raise ValueError("Unexpected video resolution")
                images[ticks[frame.pts]] = frame.to_ndarray(format="rgb24")
            if frame.pts >= max(ticks):
                break
    if set(images) != wanted:
        raise ValueError("Missing video frames")
    return images


def measure(task, root):
    flips = artificial_swaps(task)
    fps = FPS[task]
    for i in episodes(task):
        idx = i if task == "lift" else 0
        shard = f"chunk-000/file-{idx:03d}"
        meta = metadata(root / "meta/episodes" / (shard + ".parquet"), i)
        views = []
        for camera in CAMERAS[task]:
            key = f"videos/observation.images.{camera}/"
            if meta[key + "file_index"] != idx or meta[key + "chunk_index"] != 0:
                raise ValueError("Unexpected video file")
            start, stop = (frame_number(meta[key + k + "_timestamp"], fps) for k in ("from", "to"))
            views.append((root / key / (shard + ".mp4"), start, stop))
        if views[0][1:] != views[1][1:]:
            raise ValueError("Different intervals for paired views")
        n = views[0][2] - views[0][1]
        plans = windows(n, fps)
        wanted = {j for seq in plans.values() for j in seq}
        if i in flips:
            views.reverse()
        truth = "inspect" if already_reversed(task) or i in flips else "keep"
        scores = {name: {} for name in plans}
        for slot, (path, start, _) in enumerate(views, 1):
            images = read_frames(path, start, wanted, fps)
            for size in SIZES:
                arrays = {j: grid(img, size) for j, img in images.items()}
                for name, indices in plans.items():
                    scores[name][f"view{slot}_{size}"] = format(motion(arrays, indices), ".9f")
            del images, arrays
        for name, values in scores.items():
            yield dict(episode=i, expected=truth, video_frames=n, rows=int(meta["length"]),
                       schedule=name, **values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=FPS)
    p.add_argument("cache", type=Path, help="Root of one pinned dataset")
    p.add_argument("--download", action="store_true", help="Fetch missing files only")
    p.add_argument("--output", type=Path, help="Save fresh scores to a new CSV")
    args = p.parse_args()
    stage(args.task, args.cache, args.download)
    rows = list(measure(args.task, args.cache))
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} scores to {args.output}")
    else:
        with (HERE / f"{args.task}.csv").open(newline="", encoding="utf-8") as f:
            previous = list(csv.DictReader(f))
        observed = [{k: str(v) for k, v in row.items()} for row in rows]
        if observed != previous:
            raise SystemExit("Scores differ. Use --output to inspect the new scores.")
        print(f"Reproduced {len(rows)} rows for {args.task}.")


if __name__ == "__main__":
    main()
