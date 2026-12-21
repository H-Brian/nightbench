"""Direct tensor equality on every forward command. Then recheck the collision with both readers."""

import json
import sys
from pathlib import Path

from real import VIEWS, get, validate


def run(w, b):
    a = get(w / "fix5461/ra", b)
    s = get(w / "release/rb", b)
    bad = get(w / "release/recorded", b)
    tests = ["release/recorded_split", "fix5461/recorded", "fix5579/recorded"]
    copies = {k: get(w / k, b) for k in tests}
    assert len(a) == 241 and len(s) == 2427
    assert all(len(r) == len(a) + len(s) for r in copies.values())
    out = {k: dict(correct=0, differ=[], errors={}) for k in copies}
    for i in (
        range(2668) if b == "torchcodec" else [0, 240, 241, 256, 2249, 2250, 2251, 2667]
    ):
        ref = a[i] if i < 241 else s[i - 241]
        for k, r in copies.items():
            try:
                item = r[i]
            except Exception as e:
                out[k]["errors"][i] = type(e).__name__
                continue
            if item["index"].item() == i and all(
                item[v].equal(ref[v]) for v in ["action", *VIEWS]
            ):
                out[k]["correct"] += 1
            else:
                out[k]["differ"].append(i)
        if i % 500 == 0:
            print(i, flush=True)
    hit = bad[2250]
    late = s[2250 - 241]
    early = s[256 - 241]
    assert hit["action"].equal(late["action"]) and not hit["action"].equal(
        early["action"]
    )
    assert all(hit[v].equal(early[v]) and not hit[v].equal(late[v]) for v in VIEWS)
    out["collision"] = dict(command=2250, both_pictures=256, verified=True)
    return out


if __name__ == "__main__":
    w, d = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    validate(w / "raw")
    for b in ["pyav", "torchcodec"]:
        r = run(w, b)
        with (d / ("confirm-" + b + ".json")).open("x") as f:
            json.dump(r, f, indent=2)
