"""Check the complete matched experiment from saved measurements, without MuJoCo."""

import argparse
import csv
import math
import re
from pathlib import Path

ONSETS = (-1, 120, 300, 440, 560, 590, 640)  # -1 means no push.
SCHEDULES = {
    "once": (0,),
    "early": (0, 200),
    "middle": (0, 400),
    "late": (0, 600),
    "three": (0, 300, 600),
    "four": (0, 200, 400, 600),
    "seven": tuple(range(0, 601, 100)),
    "last_only": (600,),
}
SAVED = Path(__file__).with_name("results.csv")


def cases():
    for onset in ONSETS:
        for position in range(16):
            for name in SCHEDULES:
                if onset < 590 or name in ("late", "seven", "last_only"):
                    yield onset, position, name


def read(path=SAVED):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(rows):
    expected = set(cases())
    starts = {}
    scores = {}
    for r in rows:
        position = int(r["position"])
        key = int(r["push_ms"]), position, r["schedule"]
        if key not in expected or key in scores:
            raise ValueError(f"Unexpected or repeated trial {key}")
        h = r["start"]
        if not re.fullmatch("[0-9a-f]{16}", h) or starts.setdefault(position, h) != h:
            raise ValueError(f"Unmatched start {key}")
        lift, force, shift, aim = (
            float(r[c]) for c in ("min_lift_mm", "min_force_N", "shift_mm", "aim_error_mm")
        )
        if not all(map(math.isfinite, (lift, force, shift, aim))):
            raise ValueError(f"Non-finite measurement {key}")
        ticks = int(r["contact_ticks"])
        if ticks not in range(126) or force < 0:
            raise ValueError(f"Invalid contact evidence {key}")
        held = lift >= 50 and ticks == 125
        if held != int(r["success"]) or (held and force <= 0):
            raise ValueError(f"Inconsistent pickup outcome {key}")
        scores[key] = held
    if set(scores) != expected or len(set(starts.values())) != 16:
        raise ValueError("Missing trials or repeated starting positions")
    return scores


def summarize(rows):
    scores = validate(rows)
    print(f"{len(scores)} paired observations. Successful lifts per 16 positions.")
    print("look times (ms)".ljust(28), "still  120  300  440  560  590  640")
    for name, times in SCHEDULES.items():
        cells = []
        for onset in ONSETS:
            values = [scores[t, i, k] for t, i, k in scores if t == onset and k == name]
            cells.append(str(sum(values)) if values else "-")
        print(",".join(map(str, times)).ljust(28), "".join(c.rjust(5) for c in cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=SAVED)
    summarize(read(parser.parse_args().path))
