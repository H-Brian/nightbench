"""Review LeRobot v3 video spans using local metadata. No writes or network calls."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def analyze(rows, views, fps):
    """Count episodes once at their highest review priority. Keep per-view counts."""
    if not views or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected video views and positive FPS")
    by_file = defaultdict(list)
    seen = set()
    for row in rows:
        i, n = row["episode_index"], row["length"]
        if type(i) != int or i < 0 or i in seen or type(n) != int or n <= 0:
            raise ValueError("Invalid episode index or length")
        seen.add(i)
        lo, hi = row.get("dataset_from_index"), row.get("dataset_to_index")
        inclusive = type(lo) == type(hi) == int and hi - lo == n - 1
        for v in views:
            p = "videos/" + v + "/"
            a, b = (row[p + k + "_timestamp"] * fps for k in ("from", "to"))
            chunk, file = (row[p + k + "_index"] for k in ("chunk", "file"))
            if any(type(x) != int or x < 0 for x in (chunk, file)):
                raise ValueError("Invalid video address")
            if not (math.isfinite(a) and math.isfinite(b) and 0 <= a <= b):
                raise ValueError("Invalid video interval")
            by_file[v, chunk, file].append((a, b, i, n, inclusive))
    if not seen:
        raise ValueError("Empty episode table")
    priority = ["check_end_convention", "short_span", "neighbor_at_risk"]
    episodes = {}
    counts = Counter()
    examples = defaultdict(list)
    for (v, chunk, file), items in sorted(by_file.items()):
        items.sort()
        for k, (a, b, i, n, inclusive) in enumerate(items):
            deficit = n - (b - a)
            if deficit < 0.5:
                continue
            next_row = items[k + 1] if k + 1 < len(items) else None
            result = "short_span"
            # A continuous next segment in the SAME camera, chunk and file.
            # The last nominal action query can now address that next segment.
            if (
                next_row
                and abs(next_row[0] - b) < 0.01
                and next_row[0] - 0.01 <= a + n - 1 < next_row[1] - 0.01
            ):
                result = "neighbor_at_risk"
            elif inclusive and abs(deficit - 1) < 0.01 and len(items) == 1:
                result = "check_end_convention"
            episodes[i] = max(episodes.get(i, -1), priority.index(result))
            counts[result] += 1
            if len(examples[result]) < 5:
                examples[result].append(
                    dict(
                        episode=i,
                        view=v,
                        rows=n,
                        span_frames=round(b - a, 5),
                        neighbor=next_row[2] if result == "neighbor_at_risk" else None,
                    )
                )
    return dict(
        episodes=len(seen),
        views=len(views),
        reviews=len(episodes),
        episodes_by_reason={
            p: sum(x == j for x in episodes.values()) for j, p in enumerate(priority)
        },
        spans_by_reason={p: counts[p] for p in priority},
        examples=dict(examples),
    )


def inspect(root):
    import pyarrow.parquet as pq

    base = Path(root) / "meta"
    info = json.loads((base / "info.json").read_text())
    if not str(info["codebase_version"]).lstrip("v").startswith("3."):
        raise ValueError("Expected LeRobot v3")
    views = sorted(v for v, f in info["features"].items() if f.get("dtype") == "video")
    columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index"] + [
        "videos/" + v + "/" + key
        for v in views
        for key in ("from_timestamp", "to_timestamp", "chunk_index", "file_index")
    ]

    def rows():
        for path in sorted((base / "episodes").rglob("*.parquet")):
            yield from pq.ParquetFile(path).read(columns=columns).to_pylist()

    result = analyze(rows(), views, info["fps"])
    if result["episodes"] != info["total_episodes"]:
        raise ValueError("Incomplete episode metadata")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    try:
        r = inspect(args.root)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(r, indent=2))
    raise SystemExit(int(bool(r["reviews"])))
