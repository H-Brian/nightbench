"""Explore the effect of choosing a picture, with and without reset annotations."""

import json
from concurrent.futures import ThreadPoolExecutor

import av

from bowls import CAM, MAIN, acquire, metadata
from features import geometry
from recount import R, measures, read


def decode(args):
    file, rows = args
    path = acquire(f"{CAM}chunk-000/file-{file:03d}.mp4")
    samples = {}
    begin = 0
    events = {}
    for r in rows:
        i = r["episode_index"]
        last = r["length"] - 1
        if r["task"] == MAIN:
            assert last > 120
            # Only raw frame count drives the grid. Marked frames for comparisons only.
            for j in [
                0,
                *range(last - 120, last + 1, 6),
                r["frames"][-1],
                r["early_frame"],
            ]:
                events[begin + j] = (i, j)
        begin += last + 1
    with av.open(str(path)) as video:
        (stream,) = video.streams.video
        assert stream.frames == begin and stream.average_rate == 30
        stream.thread_count = 2
        for k, frame in enumerate(video.decode(stream)):
            assert frame.pts * frame.time_base * 30 == k and not frame.is_corrupt
            if k in events:
                samples[events[k]] = frame.reformat(
                    width=384, height=288, format="rgb24", interpolation="BILINEAR"
                ).to_ndarray()
        assert k + 1 == begin and len(samples) == len(events)
    out = []
    for r in rows:
        if r["task"] != MAIN:
            continue
        i = r["episode_index"]
        last = r["length"] - 1

        def score(j):
            return round(float(geometry(samples[i, 0], samples[i, j])[0]), 10)

        grid = [score(j) for j in range(last - 120, last + 1, 6)]
        persistent = max(min(grid[j : j + 3]) for j in range(19))
        out.append(
            dict(
                idx=i,
                y=int(r["success"]),
                marked=r["reset_start"] >= 0,
                grid=grid,
                scores=dict(
                    raw_end=grid[-1],
                    raw_1s=grid[-6],
                    raw_any=max(grid),
                    raw_sustained=persistent,
                    marked_end=score(r["frames"][-1]),
                    marked_1s=score(r["early_frame"]),
                ),
            )
        )
    return out


def report(rows):
    totals = {}
    for m in rows[0]["scores"]:
        totals[m] = measures(rows, lambda x: x["scores"][m])
        totals[m]["success_ids_flagged"] = [
            x["idx"] for x in rows if x["y"] and x["scores"][m] < 0
        ]
        totals[m]["failure_ids_cleared"] = [
            x["idx"] for x in rows if not x["y"] and x["scores"][m] > 0
        ]
        totals[m]["corrections_found"] = [
            x["idx"] for x in rows if x["idx"] in (29, 30) and x["scores"][m] < 0
        ]
    return totals


def main():
    records = metadata()
    with ThreadPoolExecutor(3) as pool:
        rows = [
            x
            for batch in pool.map(
                decode,
                [(j, [r for r in records if r["file_index"] == j]) for j in range(7)],
            )
            for x in batch
        ]
    assert len(rows) == 67
    for fname, mode in [("bowls", "marked_end"), ("bowls_earlier", "marked_1s")]:
        assert {r["idx"]: r["scores"]["color"] for r in read(fname)} == {
            r["idx"]: r["scores"][mode] for r in rows
        }
    result = {"rows": rows, "summary": report(rows)}
    (R / "timing.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result["summary"])


if __name__ == "__main__":
    main()
