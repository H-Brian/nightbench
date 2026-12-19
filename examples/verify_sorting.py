"""Fetch four pinned public files into a temporary folder and check the published grouping."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

try:
    from nightbench.checks import scan
except ModuleNotFoundError as exc:
    raise SystemExit(
        "From the repository root run python -m pip install . first."
    ) from exc


def main():
    files = json.loads(Path(__file__).with_name("sorting.json").read_text())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for r in files:
            p = root / r["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(r["url"], timeout=90) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != r["sha256"]:
                raise ValueError(f"Unexpected file digest for {p.name}")
            p.write_bytes(raw)
        results = {k: scan(root, k) for k in ["video", "motion"]}
        gold = {}
        source = json.loads((root / "meta/split_order.json").read_text())
        for i, r in enumerate(source["origin_per_new"]):
            gold.setdefault(r["episode"], []).append(i)
        pair_sets = []
        for k, r in results.items():
            pair_sets.append({tuple(link["episodes"]) for link in r["links"]})
            if r["groups"] != sorted(gold.values()) or r["overlapping_pairs"] != 550:
                raise ValueError("Result differs from reference")
            print(
                k,
                r["episodes"],
                "clips,",
                r["overlapping_pairs"],
                "pairs,",
                r["group_count"],
                "groups matching publisher",
            )
        if pair_sets[0] != pair_sets[1]:
            raise ValueError("Methods disagree on direct pairs")


if __name__ == "__main__":
    main()
