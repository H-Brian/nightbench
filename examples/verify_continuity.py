"""Evaluate possible joins against independent labels and planted cuts."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from urllib.request import urlopen

try:
    import numpy as np

    from nightbench.checks import combine, motion, skip_holds, trajectories, video
    from nightbench.continuity import inspect
except ModuleNotFoundError as exc:
    raise SystemExit("Run python -m pip install . from the checkout first.") from exc


PINS = {
    p["file"]: p
    for p in json.loads(Path(__file__).with_name("continuity.json").read_text())
}


def fetch(root, name):
    pin = PINS[name]
    dest = root / name
    if dest.exists():
        data = dest.read_bytes()
    else:
        with urlopen(pin["url"], timeout=120) as stream:
            data = stream.read(24 * 1024 * 1024 + 1)
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"Unexpected file digest for {name}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)
    return dest


def evaluate(rows, labels, baseline=False):
    # These pinned inputs have equal state and action widths.
    if set(rows) != set(labels) or {x.shape[1] for x in rows.values()} not in (
        {12},
        {14},
    ):
        raise ValueError("Unexpected benchmark layout")
    keys = list(rows)
    shuffled = list(range(len(rows)))
    Random(101).shuffle(shuffled)
    restore = dict(zip(shuffled, keys))
    result = inspect(
        {k: rows[v] for k, v in restore.items()},
        next(iter(rows.values())).shape[1] // 2,
        baseline=baseline,
    )
    guesses = {
        (restore[c["before"]], restore[c["after"]]) for c in result["candidates"]
    }
    # The map is used only for evaluation. Direction and exact component membership matter.
    expected = defaultdict(list)
    for k, (parent, start, end) in labels.items():
        expected[parent].append(k)
    boundaries = defaultdict(set)
    for group in expected.values():
        group.sort(key=lambda i: labels[i][1])
        for a, b in itertools.pairwise(group):
            gap = labels[b][1] - labels[a][2]
            boundaries["touching" if gap == 0 else "gap" if gap > 0 else "overlap"].add(
                (a, b)
            )
    gold = set().union(*boundaries.values())
    groups = combine(rows, [(a, b, {}) for a, b in guesses])["groups"]
    truth = {frozenset(v) for v in expected.values()}
    recovered = truth.intersection(map(frozenset, groups))
    return {
        "clips": len(rows),
        "estimated_hold": result["estimated_hold_frames"],
        "correct": len(guesses & gold),
        "wrong": len(guesses - gold),
        "missed": len(gold - guesses),
        "sources": len(truth),
        "components": len(groups),
        "intact_sources": len(recovered),
        "by_boundary": {
            k: {"found": len(guesses & v), "total": len(v)}
            for k, v in boundaries.items()
        },
    }


def negative_control(rows, by_parent):
    """Draw one clip per recording. Any proposed join is spurious."""
    pools = np.array([[i for _, i in sorted(v)] for v in by_parent.values()])
    result = {}
    for baseline in (True, False):
        counts = []
        for seed in (101, 202, 303):
            rng = np.random.default_rng(seed)
            for _ in range(100):
                keys = pools[
                    np.arange(len(pools)), rng.integers(pools.shape[1], size=len(pools))
                ]
                test = {int(i): rows[i] for i in keys}
                counts.append(inspect(test, 6, baseline=baseline)["candidate_count"])
        result["endpoints" if baseline else "continuity"] = {
            "draws": len(counts),
            "total_wrong": sum(counts),
            "draws_with_errors": sum(k > 0 for k in counts),
            "min_wrong": min(counts),
            "max_wrong": max(counts),
        }
    return result


def published(root, indices):
    rows, labels = {}, {}
    for n in indices:
        offset = len(rows)
        clips = trajectories([fetch(root, f"{n}.parquet")])
        rows.update({offset + i: x for i, x in clips.items()})
        with fetch(root, f"{n}.map").open(encoding="utf-8-sig") as stream:
            if n in (6, 7):
                for r in json.load(stream):
                    labels[offset + r["episode_index"]] = (
                        r["source"],
                        *r["source_frames"],
                    )
            else:
                fields = (
                    ("sub_episode", "source_episode", "source_start", "source_end")
                    if n == 10
                    else (
                        "episode_index",
                        "parent_episode_index",
                        "source_start_frame",
                        "source_end_frame_exclusive",
                    )
                )
                for r in csv.DictReader(stream):
                    i, parent, start, end = (int(r[k]) for k in fields)
                    labels[offset + i] = (parent, start, end)
    out = evaluate(rows, labels)
    if indices == [10]:
        out["endpoint_baseline"] = evaluate(rows, labels, baseline=True)
        fps = json.loads(fetch(root, "meta/info.json").read_text())["fps"]
        ids, hits = video(
            [fetch(root, "meta/episodes/chunk-000/file-000.parquet")], fps
        )
        if ids != set(rows):
            raise ValueError("Inconsistent mug metadata")
        out["video_pairs"] = combine(ids, hits)["overlapping_pairs"]
        out["motion_pairs"] = len(motion(rows, 9))
        # Use the publisher's hold length. These are deliberately post hoc settings.
        if {len(rows[i]) - (end - start) for i, (_, start, end) in labels.items()} != {
            50
        }:
            raise ValueError("Unexpected hold lengths")
        trimmed = skip_holds(rows, 50)
        out["raw_min_5"] = len(motion(rows, 5))
        out["trimmed_min_9"] = len(motion(trimmed, 9))
        pairs = {(i, j, r["shared_frames"]) for i, j, r in motion(trimmed, 5)}
        expected = {
            (i, j, hi - lo)
            for i, (s, start, hi) in labels.items()
            for j, (t, lo, end) in labels.items()
            if s == t and start < lo < hi < end
        }
        out["trimmed_min_5"] = {
            "correct": len(pairs & expected),
            "wrong": len(pairs - expected),
            "missed": len(expected - pairs),
        }
        if pairs != expected or len(pairs) != 50:
            raise ValueError("Unexpected short-overlap matches")
        for side in (0, -1):
            by_parent = defaultdict(list)
            for i, (source, lo, _) in labels.items():
                by_parent[source].append((lo, i))
            keys = [sorted(v)[side][1] for v in by_parent.values()]
            control = evaluate({k: rows[k] for k in keys}, {k: labels[k] for k in keys})
            out["first_only_wrong" if side == 0 else "last_only_wrong"] = control[
                "wrong"
            ]
        out["mixed_negative_control"] = negative_control(rows, by_parent)
    return out


def planted(root, names):
    rows = trajectories([fetch(root, f) for f in names])
    out = {"uncut": evaluate(rows, {i: (i, 0, len(x)) for i, x in rows.items()})}
    for gap in (0, 3):
        clips, labels = {}, {}
        for i, x in rows.items():
            if len(x) < 80:
                continue
            mid = len(x) // 2
            for start, end in [(0, mid), (mid + gap, len(x))]:
                k = len(clips)
                clips[k] = x[start:end]
                labels[k] = (i, start, end)
        out[f"missing_{gap}"] = evaluate(clips, labels)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Reuse verified downloads")
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Also run other source maps and planted cuts",
    )
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        root = args.cache or Path(temp)
        report = {"mug": published(root, [10])}
        if args.controls:
            for key, ids in [("pick_a", [4]), ("pick_b", [5]), ("isaac", [6, 7])]:
                report[key] = published(root, ids)
            for key, names in [
                ("sim_lift", ["8.parquet"]),
                ("box", ["14.parquet"]),
                ("rebel", sorted(k for k in PINS if k.startswith("b/"))),
                ("towa", ["towa.parquet"]),
            ]:
                report[key] = planted(root, names)
            for tag in ("so101-002", "so101-029", "so101-030"):
                report[tag] = planted(
                    root, sorted(k for k in PINS if k.startswith(tag + "/"))
                )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
