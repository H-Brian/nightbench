"""Transfer the fixed rules to a different keyframe cadence. Still synthetic."""

import json
import sys
from pathlib import Path

from build import capture
from hole import run
from intervals import scan
from loss import classify, generate, suggest


def study(w):
    a = w / "gop8"
    capture(a, [0], lengths=[24], gop=8)
    baseline = run(a)
    assert all(not classify(baseline[b]) for b in ["pyav", "torchcodec"])
    assert baseline["remaining_keyframes"] == [0, 8, 16]
    out = {}
    for i in range(1, 23):
        path = w / ("alternate" + str(i))
        generate(a, path, i)
        wrist = next(t for t in scan(path) if t["camera"].endswith(".wrist"))
        assert wrist["no_time"] == [[i, i]]
        result = run(path)
        case = out[i] = dict(
            keys=result["remaining_keyframes"],
            read=result,
            pred=suggest(i, result["remaining_keyframes"], 24),
        )
        for b in ["pyav", "torchcodec"]:
            case[b] = classify(result[b])
        print(i, flush=True)
    return {"control": baseline, "cases": out}


if __name__ == "__main__":
    z = study(Path(sys.argv[1]).resolve())
    with (Path(sys.argv[2]) / "challenge.json").open("x") as f:
        json.dump(z, f, indent=1)
