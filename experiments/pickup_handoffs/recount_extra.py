"""Check additional matched rollouts and report paired results against early keep."""

import argparse
from pathlib import Path
import json, hashlib
import numpy as np
from analyze import summarize, index_block, BOOT_SEED, BLOCKS, RESAMPLES


def extra_scores(base, extra):
    if not __debug__:
        raise ValueError("Use ordinary Python without -O")
    methods = ("restore", "replace", "original", "keep")
    indexed = []
    for b in range(BLOCKS):
        fn = f"block-{b:02d}.json"
        primary = json.loads((base / fn).read_text())
        rows, seeds = index_block(primary)
        more = json.loads((extra / fn).read_text())
        assert b == more["block"] == primary["block"]
        assert len(more["test"]) == 96
        poses = {r["seed"]: r["pose"] for r in primary["test"]}
        for r in more["test"]:
            key = r["seed"], 96, r["method"]
            assert (
                r["seed"] in seeds["test"]
                and r["method"] in methods[:-1]
                and key not in rows
            )
            assert poses[r["seed"]] == r["pose"]
            assert r["hits"][:126] == rows[r["seed"], 96, "keep"][:126]
            assert len(r["hits"]) == 226 and set(r["hits"]) <= set("01")
            rows[key] = r["hits"]
        indexed.append((rows, seeds))
    draws = np.random.default_rng(BOOT_SEED).integers(BLOCKS, size=(RESAMPLES, BLOCKS))
    return summarize(indexed, "test", 96, methods, draws)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("out"))
    p.add_argument("--extra", type=Path, default=Path("extra"))
    a = p.parse_args()
    assert (
        hashlib.sha256(Path("FOLLOWUP.md").read_bytes()).hexdigest()
        == Path("FOLLOWUP.sha256").read_text().split()[0]
    )
    print(json.dumps(extra_scores(a.input, a.extra), indent=2))
