"""Recheck 128 pinned public LeRobot layouts (~690 MB, no video files)."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

try:
    from nightbench.checks import scan
    from nightbench.mix_data import load_source
except ModuleNotFoundError as exc:
    raise SystemExit("Install Nightbench first with python -m pip install .") from exc


def allowed(record, kind):
    return 0 < record[kind + "_files"] <= 8 and record[kind + "_bytes"] <= 75_000_000


def fetch(record, root, cache):
    """Stage only files covered by the pinned hashes. Do not trust extra cached shards."""
    dataset, revision = record["dataset"], record["revision"]
    if not re.fullmatch(r"so10[01]-[0-9]{3}", record["tag"]):
        raise ValueError("Invalid sample tag")
    base = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/"
    for name, (size, digest) in record["inputs"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or size > 75_000_000:
            raise ValueError(f"Invalid manifest entry {name}")
        if cache:
            data = (cache / record["tag"] / name).read_bytes()
        else:
            with urlopen(base + quote(name), timeout=120) as response:
                data = response.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Check failed for {dataset}/{name}")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    if (
        info.get("codebase_version") != "v3.0"
        or info["total_episodes"] != record["episodes"]
    ):
        raise ValueError(f"Unexpected format or count for {dataset}")
    if info["total_episodes"] >= 100:
        for kind in ["meta", "data"]:
            if allowed(record, kind):
                paths = list((root / kind).rglob("*.parquet"))
                if (len(paths), sum(p.stat().st_size for p in paths)) != (
                    record[kind + "_files"],
                    record[kind + "_bytes"],
                ):
                    raise ValueError(f"Incomplete {kind} input for {dataset}")


def summarize(records, folder):
    eligible = [r for r in records if r.get("episodes", 0) >= 100]
    video, mix, sources = Counter(), Counter(), defaultdict(set)
    interval_hits, exclusions = {}, {}
    namespaces, schemas = {}, {}
    for record in eligible:
        tag = record["tag"]
        root = folder / tag
        if allowed(record, "meta"):
            try:
                result = scan(root, "video")
            except ValueError as exc:
                exclusions[tag + "/video"] = str(exc)
            else:
                video["datasets"] += 1
                video["episodes"] += result["episodes"]
                if result["overlapping_pairs"]:
                    interval_hits[tag] = result["overlapping_pairs"]
        if allowed(record, "data"):
            try:
                schema, episodes = load_source(root)
            except ValueError as exc:
                exclusions[tag + "/mix"] = str(exc)
            else:
                namespaces[tag] = record["dataset"].split("/", 1)[0].casefold()
                schemas[tag] = (
                    schema["fps"],
                    schema["state_width"],
                    schema["action_width"],
                )
                mix["datasets"] += 1
                mix["episodes"] += len(episodes)
                for entry in episodes.values():
                    if entry["constant"]:
                        mix["excluded_episodes"] += 1
                    else:
                        sources[entry["motion"]].add(tag)

    pairs = Counter(
        pair for tags in sources.values() for pair in combinations(sorted(tags), 2)
    )
    cross_namespace = [
        (a, b) for a, b in combinations(namespaces, 2) if namespaces[a] != namespaces[b]
    ]
    return {
        "search_results": len(records),
        "excluded_before_scan": dict(
            Counter(r["excluded"] for r in records if "excluded" in r)
        ),
        "v3_layouts": sum("inputs" in r for r in records),
        "at_least_100_episodes": len(eligible),
        "video_over_budget": sum(not allowed(r, "meta") for r in eligible),
        "mix_over_budget": sum(not allowed(r, "data") for r in eligible),
        "excluded_after_validation": exclusions,
        "video": dict(video),
        "video_overlap_pairs_by_dataset": interval_hits,
        "mix": dict(mix),
        "mix_possible_dataset_pairs": mix["datasets"] * (mix["datasets"] - 1) // 2,
        "mix_cross_namespace_pairs": len(cross_namespace),
        "mix_cross_namespace_pairs_same_fps_and_widths": sum(
            schemas[a] == schemas[b] for a, b in cross_namespace
        ),
        "mix_cross_namespace_pairs_with_matches": sum(
            namespaces[a] != namespaces[b] for a, b in pairs
        ),
        "mix_datasets_sharing_motion": len({tag for pair in pairs for tag in pair}),
        "mix_distinct_shared_motions": sum(len(tags) > 1 for tags in sources.values()),
        "mix_pair_counts": {
            f"{left} + {right}": n for (left, right), n in sorted(pairs.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        type=Path,
        help="Read a local snapshot at DIR/<tag>/<path> instead of downloading.",
    )
    args = parser.parse_args()
    records = json.loads(
        Path(__file__).with_name("survey.json").read_text(encoding="utf-8")
    )
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [
                pool.submit(fetch, r, folder / r["tag"], args.offline)
                for r in records
                if "inputs" in r
            ]
            for job in jobs:
                job.result()
        print(json.dumps(summarize(records, folder), indent=2))


if __name__ == "__main__":
    main()
