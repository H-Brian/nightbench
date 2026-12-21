"""Only alter generated fixtures. The public recording is read-only."""

import json
import shutil
import sys
from pathlib import Path

import av

from build import capture, track
from probe import check


def mutate(a, d, mode):
    shutil.copytree(a, d)
    with av.open(str(track(a, 1))) as src, av.open(str(track(d, 1)), "w") as dst:
        s = src.streams.video[0]
        out = dst.add_stream_from_template(s)
        assert str(s.time_base) == "1/15360"
        for i, p in enumerate(src.demux(s)):
            if not p.size:
                continue
            assert p.pts == p.dts == 512 * i
            if mode == "gap" and 8 <= i <= 15:
                p.pts += 2
                p.dts += 2
            if mode == "tail" and i == 23:
                p.duration += 1
            if mode == "missing" and i == 12:
                continue
            p.stream = out
            dst.mux(p)


if __name__ == "__main__":
    w = Path(sys.argv[1]).resolve()
    capture(w / "swap", [0], with_error=True, lengths=[24])
    capture(w / "repeat", [0], lengths=[24], repeat=True)
    for k in ["tail", "gap", "missing"]:
        mutate(w / "release/a", w / k, k)
    results = {}
    for k in ["swap", "repeat", "tail", "gap"]:
        results[k] = {}
        for backend in ["pyav", "torchcodec"]:
            r = check(w / k, list(range(24)), backend, 32768)
            results[k][backend] = r
            print(k, backend, r["summary"], flush=True)
    with (Path(sys.argv[2]) / "controls.json").open("x") as f:
        json.dump(results, f, indent=1)
