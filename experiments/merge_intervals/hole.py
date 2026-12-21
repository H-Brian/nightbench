"""An intentional missing key picture is a decoder counterexample, not a clock change."""

import json
import sys
from pathlib import Path

import av

from build import VIEWS, read, track
from probe import marker


def run(p):
    z = {}
    for bk in ["pyav", "torchcodec"]:
        dataset = read(p, bk)
        table = {}
        for i in range(24):
            try:
                r = dataset[i]
            except Exception as e:
                table[i] = type(e).__name__
            else:
                assert r["action"][0].item() == i
                try:
                    table[i] = [marker(r[k]) - n * 32768 for n, k in enumerate(VIEWS)]
                except AssertionError:
                    table[i] = "indeterminate marker"
        z[bk] = table
    with av.open(str(track(p, 1))) as clip:
        z["remaining_keyframes"] = [
            round(float(x.pts * x.time_base) * 30)
            for x in clip.demux(video=0)
            if x.pts is not None and x.is_keyframe
        ]
    return z


if __name__ == "__main__":
    out = run(Path(sys.argv[1]).resolve() / "missing")
    with (Path(sys.argv[2]) / "hole.json").open("x") as f:
        json.dump(out, f)
    print(out)
