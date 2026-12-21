"""Exploratory stress test for single missing packets, with unique synthetic markers."""

import json
import shutil
import sys
from pathlib import Path

import av

from build import track
from hole import run
from intervals import scan


def suggest(first, keyframes, n):
    stop = next((j for j in keyframes if j > first), n)
    return {
        "time": [first],
        "through_key": list(range(first, stop)),
        "through_key_and_tail": sorted(set(range(first, stop)) | {n - 1}),
    }


def classify(table):
    events = {}
    for i, v in table.items():
        if type(v) == str:
            events[i] = v
        elif v != [i, i]:
            assert v[0] == i
            events[i] = "other wrist marker"
    return events


def generate(a, d, omit):
    shutil.copytree(a, d)
    with av.open(str(track(a, 1))) as src, av.open(str(track(d, 1)), "w") as dst:
        s = src.streams.video[0]
        out = dst.add_stream_from_template(s)
        for i, p in enumerate(src.demux(s)):
            if not p.size:
                continue
            assert p.pts == p.dts == 512 * i
            if i == omit:
                continue
            p.stream = out
            dst.mux(p)


def experiment(w):
    out = {}
    for omit in [i for i in range(1, 23) if i != 12]:
        path = w / ("omit" + str(omit))
        generate(w / "release/a", path, omit)
        wrist = next(t for t in scan(path) if t["camera"].endswith(".wrist"))
        assert wrist["no_time"] == [[omit, omit]]
        info = run(path)
        z = out[omit] = dict(
            keys=info["remaining_keyframes"],
            tested=list(range(24)),
            read=info,
            pred=suggest(wrist["no_time"][0][0], info["remaining_keyframes"], 24),
        )
        for b in ["pyav", "torchcodec"]:
            z[b] = classify(info[b])
        print(omit, z["pyav"], z["torchcodec"], flush=True)
    return out


if __name__ == "__main__":
    results = experiment(Path(sys.argv[1]).resolve())
    with (Path(sys.argv[2]) / "loss.json").open("x") as f:
        json.dump(results, f, indent=1)
