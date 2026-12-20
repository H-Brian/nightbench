"""Recount motion scores offline using Python's standard library."""
import csv
import random
from collections import Counter
from pathlib import Path

from inspect_pair import SCHEDULES, SIZES, decide, samples, vote

HERE = Path(__file__).resolve().parent
FPS = {"eraser": 30, "lift": 20, "box": 10}
STARTS = (5, 20, 35, 55, 75)
FIELDS = ["episode", "expected", "video_frames", "rows", "schedule"] + [
    f"view{v}_{n}" for n in SIZES for v in (1, 2)
]


def episodes(task):
    if task == "eraser":
        return [i for i in range(25) if i % 6]  # Omit the five pilot recordings.
    return list(range({"lift": 32, "box": 50}[task]))


def already_reversed(task):
    # The B601 publisher reports that both streams were already switched on disk.
    return task == "box"


def artificial_swaps(task):
    choices = episodes(task)
    if already_reversed(task):
        return set()
    return set(random.Random(8129).sample(choices, len(choices) // 2))


def windows(n, fps):
    plans = {f"even{k}": samples(n, k) for k in (2, *SCHEDULES)}
    start = n * 35 // 100
    for label, gap in (("adjacent", 1), ("short", fps // 10), ("long", round(49 * fps / 30))):
        plans[label] = [start, start + gap]
    for percent in STARTS:
        start = n * percent // 100
        plans[f"start{percent}"] = [start, start + round(fps / 3)]
    if any(indices[-1] >= n for indices in plans.values()):
        raise ValueError("A sample falls outside this recording")
    return plans


def load(task, path=None):
    reversed_ids = artificial_swaps(task)
    result = {}
    lengths = {}
    with (path or HERE / f"{task}.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected columns")
        for row in reader:
            i, n, count = map(int, (row["episode"], row["video_frames"], row["rows"]))
            key = (i, row["schedule"])
            extra = {17: 27, 35: 20, 41: 23}.get(i, 0) if task == "box" else 0
            if n - count != extra or n != lengths.setdefault(i, n) or count <= 0:
                raise ValueError("Video boundaries disagree with the study")
            truth = "inspect" if already_reversed(task) or i in reversed_ids else "keep"
            if key in result or truth != row["expected"] or None in row:
                raise ValueError("Duplicate or malformed score row")
            pairs = {p: (float(row[f"view1_{p}"]), float(row[f"view2_{p}"])) for p in SIZES}
            for pair in pairs.values():
                vote(*pair)  # Check finite bounds.
            result[key] = (truth, pairs)
    expected = {(i, s) for i in episodes(task) for s in windows(lengths[i], FPS[task])}
    if set(result) != expected:
        raise ValueError("Incomplete schedule or unexpected episode")
    return result


def counts(rows, rule, pixels=192, exclude=()):
    totals = Counter()
    for i in sorted({k[0] for k in rows} - set(exclude)):
        if rule == "agree":
            answer = decide({k: rows[i, f"even{k}"][1][pixels] for k in SCHEDULES})
        else:
            answer = vote(*rows[i, rule][1][pixels])
        truth = rows[i, "even5"][0]
        if answer == "uncertain":
            totals["uncertain"] += 1
        elif answer == truth:
            totals["correct"] += 1
        elif answer == "inspect":
            totals["false alarm"] += 1
        else:
            totals["missed"] += 1
    return tuple(totals[k] for k in ("correct", "false alarm", "missed", "uncertain"))


if __name__ == "__main__":
    print("Collection  Schedule    Right  False alarm  Missed  Unsure")
    for name in FPS:
        data = load(name)
        for rule in ("even2", "even3", "even5", "even9", "agree", "start5", "start35"):
            a, b, c, d = counts(data, rule)
            print(f"{name:12}{rule:12}{a:5}{b:13}{c:8}{d:8}")
    print("B601 without episodes 17, 35 and 41:", counts(load("box"), "even5", exclude=(17, 35, 41)))
