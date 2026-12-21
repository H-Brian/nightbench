"""Record actual single-row reader outcomes, checking both camera markers."""

from collections import Counter

import av
import numpy as np
import pyarrow.parquet as pq

from build import VIEWS, read


def marker(image):
    bars = image[0, 48, 8::16].numpy()
    assert len(bars) in (8, 16) and min(abs(bars - 0.5)) > 0.25
    return int.from_bytes(np.packbits(bars > 0.5).tobytes(), "big")


def decode(path):
    with av.open(str(path)) as movie:
        marks = [
            marker_rgb(f.to_ndarray(format="rgb24")) for f in movie.decode(video=0)
        ]
    return marks


def marker_rgb(image):
    bars = image[48, 8::16, 0]
    assert len(bars) in (8, 16) and min(abs(bars.astype(int) - 128)) > 60
    return int.from_bytes(np.packbits(bars > 128).tobytes(), "big")


def check(path, codes, backend, flag=128):
    ds = read(path, backend)
    assert len(ds) == len(codes)
    rows = sorted(
        [
            r
            for p in (path / "data").rglob("*.parquet")
            for r in pq.read_table(
                p, columns=["index", "action", "timestamp", "episode_index"]
            ).to_pylist()
        ],
        key=lambda r: r["index"],
    )
    assert [r["action"][0] for r in rows] == codes
    out = {"rows": len(codes), "commands": codes, "batch": {}, "views": {}}
    for j, key in enumerate(VIEWS):
        marks = [
            n for p in sorted((path / "videos" / key).rglob("*.mp4")) for n in decode(p)
        ]
        assert len(marks) == len(codes)
        out["views"][key] = {"linear_markers": marks, "wrong": {}, "errors": {}}
    outcomes = Counter()
    for i, code in enumerate(codes):
        row = rows[i]
        assert row["index"] == i
        try:
            item = ds[i]
        except Exception as exc:
            error = type(exc).__name__
            out["batch"][str(i)] = error
            outcomes[error] += 1
            item = None
        else:
            assert item["action"][0].item() == code and item["index"].item() == i
        bad = False
        for j, key in enumerate(VIEWS):
            cam = out["views"][key]
            if item is None:
                # A failing camera stops a full row. Retry each view by itself with the identical query.
                try:
                    frame = ds.reader._query_videos(
                        {key: [row["timestamp"]]}, row["episode_index"]
                    )[key]
                except Exception as exc:
                    cam["errors"][str(i)] = type(exc).__name__
                    continue
            else:
                frame = item[key]
            got = marker(frame)
            if got != code + flag * j:
                cam["wrong"][str(i)] = got
                bad = True
        if item is not None:
            outcomes["wrong" if bad else "correct"] += 1
            if bad:
                out["batch"][str(i)] = "wrong"
    out["summary"] = dict(outcomes)
    return out
