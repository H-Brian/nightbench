"""Independently reconstruct the lower-frequency selection and paired totals."""

from pathlib import Path
import numpy as np
import json, hashlib, argparse
from analyze import summarize, BOOT_SEED, BLOCKS, RESAMPLES


def recount(folder):
    if not __debug__:
        raise ValueError("Use ordinary Python without -O")
    methods = ("restore", "replace", "original", "keep")
    indexed = []
    for b in range(16):
        d = json.loads((folder / f"block-{b:02d}.json").read_text())
        assert d["block"] == b
        rng = np.random.default_rng(903000 + b)
        assert d["teacher_ids"] == rng.choice(50, 6, replace=False).tolist()
        seeds = list(range(910000 + 100 * b, 910018 + 100 * b))
        assert len(d["disagreement"]) == 18 and np.isfinite(d["disagreement"]).all()
        order = sorted(range(18), key=lambda i: -d["disagreement"][i])
        selected = sorted(seeds[i] for i in order[:2])
        assert selected == d["selected"]
        assert (
            sorted(
                rng.choice(
                    [s for s in seeds if s not in selected], 2, replace=False
                ).tolist()
            )
            == d["placebo"]
        )
        assert len(d["base"]) == len(d["switched"]) == 2
        for s, u, v in zip(selected, d["base"], d["switched"]):
            assert (
                s == u["seed"] == v["seed"]
                and u["pose"] == v["pose"]
                and u["hits"][:96] == v["hits"][:96]
            )
        test = list(range(920000 + 100 * b, 920032 + 100 * b))
        assert len(d["test"]) == 128
        rows = {}
        states = {}
        for r in d["test"]:
            s, m, h = r["seed"], r["method"], r["hits"]
            assert s in test and m in methods and len(h) == 226 and set(h) <= set("01")
            assert len(r["pose"]) == 7 and np.isfinite(r["pose"]).all()
            assert states.setdefault(s, (r["pose"], h[:126])) == (r["pose"], h[:126])
            assert (s, 96, m) not in rows
            rows[s, 96, m] = h
        indexed.append((rows, {"test": test}))
    draws = np.random.default_rng(BOOT_SEED).integers(BLOCKS, size=(RESAMPLES, BLOCKS))
    return summarize(indexed, "test", 96, methods, draws)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path, nargs="?", default=Path("fresh"))
    a = p.parse_args()
    assert (
        hashlib.sha256(Path("REPLICATION.md").read_bytes()).hexdigest()
        == Path("REPLICATION.sha256").read_text().split()[0]
    )
    print(json.dumps(recount(a.dir), indent=2))
