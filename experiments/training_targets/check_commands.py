"""Read-only look-ahead check for a local LeRobot folder. No models or image reads."""

import argparse
from pathlib import Path
from collections import defaultdict
import json
from oracle.oracle import count


def read(folder, key, episodes):
    import pyarrow.parquet as pq

    expected = json.loads((folder / "meta/info.json").read_text())
    traces = defaultdict(list)
    last = -1
    for p in sorted((folder / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(p).iter_batches(columns=["episode_index", "frame_index", key]):
            if any(k not in batch.schema.names for k in ["episode_index", "frame_index", key]):
                raise ValueError(
                    f"Unknown control history or missing indices in {p.name}. No autonomy claim possible."
                )
            ep, frame, control = (
                batch.column(k).to_pylist() for k in ["episode_index", "frame_index", key]
            )
            for i, j, h in zip(ep, frame, control, strict=True):
                if type(i) is not int or i < 0 or i not in (last, last + 1) or j != len(traces[i]):
                    raise ValueError(
                        "Need consecutive whole episodes and frame numbers starting at zero"
                    )
                last = i
                if isinstance(h, list) and len(h) == 1:
                    h = h[0]
                if h not in (0, 1):
                    raise ValueError("Missing or ambiguous control flag")
                traces[i].append(int(h))
    if (
        not traces
        or len(traces) != expected["total_episodes"]
        or sum(map(len, traces.values())) != expected["total_frames"]
    ):
        raise ValueError("Incomplete dataset")
    if episodes is not None:
        if (
            not episodes
            or any(type(i) is not int or i not in traces for i in episodes)
            or len(set(episodes)) != len(episodes)
        ):
            raise ValueError("Need unique, available episode IDs")
        traces = {i: traces[i] for i in episodes}
    return traces


def inspect(traces, width):
    if not traces or type(width) is not int or width < 1:
        raise ValueError("Need nonempty traces and positive command count")
    details = {}
    for ep, bits in traces.items():
        changes = [i for i, b in enumerate(bits) if b and i and not bits[i - 1]]
        if not changes:
            continue
        starts = []
        next_human = len(bits)
        for i in range(len(bits) - 1, -1, -1):
            if bits[i]:
                next_human = i
            elif next_human < len(bits) and next_human - i < width:
                starts.append(i)
        starts.reverse()
        if not starts:
            continue
        ranges = []
        for j in starts:
            if ranges and ranges[-1][1] == j:
                ranges[-1][1] += 1
            else:
                ranges.append([j, j + 1])
        details[ep] = dict(human_switches=changes, robot_starts_including_human=ranges)
    stats = count(list(traces.values()), width)
    assert (
        sum(b - a for v in details.values() for a, b in v["robot_starts_including_human"])
        == stats["policy_starts_with_help"]
    )
    return dict(episodes=len(traces), horizon=width, counts=stats, crossovers=details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "--column",
        default="is_intervention",
        help="One means human, zero means software for this command.",
    )
    cli.add_argument("--horizon", type=int, required=True)
    cli.add_argument("--selection", type=Path, help="JSON array or object with selected episode IDs")
    args = cli.parse_args()
    e = None
    if args.horizon < 1:
        cli.error("Horizon must be positive")
    if args.selection:
        e = json.loads(args.selection.read_text())
        if isinstance(e, dict):
            e = e["selected"]
    print(json.dumps(inspect(read(args.folder, args.column, e), args.horizon), indent=2))
