"""Exploratory extension using the full clip. All rows refer to the same 30 attempts."""

import math
import statistics

from .run import HERE, TASKS, av, json, locate, selection, sign, summarize, verify


def center(xs):
    good = [(x, a) for x, a in xs if x is not None]
    if len(good) < max(3, math.ceil(len(xs) / 4)):
        return None, 0
    return statistics.median(x for x, a in good), statistics.median(a for x, a in good)


def motion(xs):
    k = math.ceil(len(xs) / 4)
    (x, a), (y, b) = center(xs[:k]), center(xs[-k:])
    if x is None or y is None or max(a, b) > 4 * min(a, b):
        return 0
    return sign(y - x, 0.12)


def main():
    rows = []
    for idx, r in selection():
        with av.open(str(verify(r["video_file_name"]))) as video:
            (s,) = video.streams.video
            s.thread_count = 1
            xs = [locate(frame.to_ndarray(format="rgb24")) for frame in video.decode(s)]
            assert len(xs) == s.frames
        still = [xs[0]] * len(xs)
        predicted = motion(xs)
        assert motion(xs[::-1]) == -predicted
        assert motion(still) == 0
        opening = xs[0][0]
        rows.append(
            dict(
                video=idx,
                label=r["quality_label"],
                direction=1 if r["task"] == TASKS[1] else -1,
                predictions={
                    "quarters": predicted,
                    "still_quarters": motion(still),
                    "still_opening": sign(0.5 - opening, 0)
                    if opening is not None
                    else 0,
                },
            )
        )
    report = {"counts": summarize(rows), "rows": rows}
    (HERE / "coverage.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["counts"])


if __name__ == "__main__":
    main()
