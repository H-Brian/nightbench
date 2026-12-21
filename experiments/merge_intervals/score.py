"""Score candidate review lists against reader outcomes on numbered synthetic rows."""

import json
import sys
from collections import Counter
from pathlib import Path


def summarize(cases):
    report = {}
    for b in ["pyav", "torchcodec"]:
        c = Counter()
        d = report[b] = {}
        for z in cases.values():
            rows = z["read"][b]
            events = {}
            for i, v in rows.items():
                if isinstance(v, str):
                    events[i] = v
                elif v != [int(i), int(i)]:
                    events[i] = "other wrist marker"
            assert len(rows) == 24 and events == z[b]
            c.update(events.values())
        d["status"] = dict(c)
        for rule in ["time", "through_key", "through_key_and_tail"]:
            hits = miss = extra = 0
            for idx, z in cases.items():
                found = set(map(int, z[b]))
                pred = set(z["pred"][rule])
                stop = next((x for x in z["keys"] if x > int(idx)), 24)
                assert (
                    pred
                    == (
                        {
                            "time": {int(idx)},
                            "through_key": set(range(int(idx), stop)),
                            "through_key_and_tail": set(range(int(idx), stop)) | {23},
                        }[rule]
                    )
                )
                hits += len(found & pred)
                miss += len(found - pred)
                extra += len(pred - found)
            d[rule] = dict(hits=hits, miss=miss, extra=extra)
    return report


if __name__ == "__main__":
    p = Path(sys.argv[1])
    z = {
        "gop4": summarize(json.loads((p / "loss.json").read_text())),
        "gop8": summarize(json.loads((p / "challenge.json").read_text())["cases"]),
    }
    with (p / "scores.json").open("x") as f:
        json.dump(z, f, indent=2)
    print(json.dumps(z))
