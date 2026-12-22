"""Recount pickup outcomes from the 226 recorded post-command hit bits.

Run with `python analyze.py out > summary.json`. Uses only NumPy and the
standard library. Recorded bits encode the simulator's contact and height
test. Poses and paired traces can be checked here, the physics cannot.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


BLOCKS = 16
RESAMPLES = 20_000
BOOT_SEED = 470611
SWITCHES = (136, 96)
METHODS = ("keep", "mask", "placebo", "sham")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def index_block(block):
    """Check each required pair and return one keyed row per rollout."""
    b = block["block"]
    ids = block["teacher_ids"]
    rng = np.random.default_rng(613000 + b)
    draw = rng.choice(50, 6, replace=False)
    require(isinstance(ids, list) and all(type(i) is int for i in ids)
            and sorted(ids) == sorted(draw.tolist()), f"block {b} teacher draw")
    train = range(710000 + 100 * b, 710018 + 100 * b)
    test = range(810000 + 100 * b, 810032 + 100 * b)
    specs = {
        "train": (train, SWITCHES, ("keep", "sham")),
        "test": (test, SWITCHES, METHODS),
        "probe": (test[:8], (136,), ("live", "frozen")),
    }
    rows = {}
    poses = {}
    selection = {}
    for group, (seeds, switches, methods) in specs.items():
        expected = {(s, t, m) for s in seeds for t in switches for m in methods}
        for row in block[group]:
            s, t, m = key = row["seed"], row["switch"], row["method"]
            where = f"block {b} {group} {key}"
            require(type(s) is int and type(t) is int and isinstance(m, str)
                    and key in expected, f"unexpected or duplicate row at {where}")
            expected.remove(key)
            pose, flag, bits = row["pose"], row["selected"], row["hits"]
            require(isinstance(pose, list) and len(pose) == 7 and all(
                type(x) in (int, float) and math.isfinite(x) for x in pose
            ), f"invalid pose at {where}")
            require(poses.setdefault(s, pose) == pose, f"unpaired pose at {where}")
            require(type(flag) is bool and selection.setdefault(s, flag) == flag,
                    f"inconsistent selection at {where}")
            require(group == "train" or not flag, f"takeover flag at {where}")
            require(isinstance(bits, str) and len(bits) == 226 and set(bits) <= {"0", "1"},
                    f"invalid hit string at {where}")
            rows[key] = bits
        require(not expected, f"block {b} {group} missing {len(expected)} rows")

    selected = [s for s in train if selection[s]]
    require(len(selected) == 6, f"block {b} requires six selected collection seeds")
    if "disagreement" in block:
        gap = np.asarray(block["disagreement"], dtype=float)
        require(gap.shape == (18,) and np.isfinite(gap).all() and (gap >= 0).all(),
                f"block {b} invalid disagreement values")
        order = np.argsort(-gap, kind="stable")
        require(selected == sorted(train[i] for i in order[:6]),
                f"block {b} wrong disagreement ranking")
    if "placebo_seeds" in block:
        candidates = [s for s in train if not selection[s]]
        placebo = rng.choice(candidates, 6, replace=False)
        require(sorted(block["placebo_seeds"]) == sorted(placebo.tolist()),
                f"block {b} wrong placebo selection")
    for s in train:
        sham = rows[s, 136, "sham"]
        require(sham == rows[s, 96, "sham"], f"sham replay changed at {s}")
        for t in SWITCHES:
            end = t if selection[s] else 226
            require(rows[s, t, "keep"][:end] == sham[:end],
                    f"collection diverged outside takeover at {s}, step {t}")
    for s in test[:8]:
        require(rows[s, 136, "live"][:60] == rows[s, 136, "keep"][:60],
                f"feedback run diverged before perturbation at {s}")
    return rows, {"test": test, "audit": selected, "probe": test[:8]}


def compare(left, right, draws):
    """Resample whole blocks after differencing paired binary outcomes."""
    wins = left & ~right
    losses = right & ~left
    margins = wins.sum(axis=1) - losses.sum(axis=1)
    simulated = margins[draws].sum(axis=1) * (100 / left.size)
    ci = np.percentile(simulated, [2.5, 97.5])
    return {
        "n": int(left.size),
        "wins": int(wins.sum()),
        "losses": int(losses.sum()),
        "both": int((left & right).sum()),
        "neither": int((~left & ~right).sum()),
        "delta_pp": 100 * int(margins.sum()) / left.size,
        "ci95_pp": ci.tolist(),
    }


def summarize(indexed, group, switch, methods, draws):
    results = {}
    for outcome, score in (
        ("sustained", lambda bits: bits.endswith("1" * 10)),
        ("any", lambda bits: "1" in bits),
    ):
        by_method = {}
        for m in methods:
            by_method[m] = np.array([
                [score(rows[s, switch, m]) for s in seeds[group]]
                for rows, seeds in indexed
            ], dtype=bool)
        counts = {
            m: {"n": int(a.size), "success": int(a.sum()), "pct": 100 * int(a.sum()) / a.size}
            for m, a in by_method.items()
        }
        contrasts = {
            f"{left}-{right}": compare(by_method[left], by_method[right], draws)
            for i, left in enumerate(methods) for right in methods[i + 1:]
        }
        results[outcome] = {"methods": counts, "contrasts": contrasts}
        if group == "audit":
            results[outcome]["rescues"] = contrasts["keep-sham"]["wins"]
            results[outcome]["reversals"] = contrasts["keep-sham"]["losses"]
    return results


def analyze(blocks):
    """Validate the fixed experiment, sort blocks and recompute all estimates."""
    blocks = list(blocks)
    ids = [block["block"] for block in blocks]
    require(all(type(i) is int for i in ids) and sorted(ids) == list(range(BLOCKS)),
            "expected exactly one block each from 0 through 15")
    indexed = [index_block(block) for block in sorted(blocks, key=lambda x: x["block"])]
    draws = np.random.default_rng(BOOT_SEED).integers(BLOCKS, size=(RESAMPLES, BLOCKS))
    return {
        "blocks": BLOCKS,
        "bootstrap": {"seed": BOOT_SEED, "resamples": RESAMPLES, "unit": "block",
                      "interval": "95% percentile"},
        "test": {str(t): summarize(indexed, "test", t, METHODS, draws) for t in SWITCHES},
        "audit": {str(t): summarize(indexed, "audit", t, ("keep", "sham"), draws)
                  for t in SWITCHES},
        "probe": summarize(indexed, "probe", 136, ("live", "frozen"), draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    paths = [directory / f"block-{i:02d}.json" for i in range(BLOCKS)]
    require(set(directory.glob("block-*.json")) == set(paths),
            f"expected block-00.json through block-15.json in {directory}")
    blocks = []
    for i, path in enumerate(paths):
        block = json.loads(path.read_text())
        require(block["block"] == i, f"wrong block ID in {path}")
        blocks.append(block)
    print(json.dumps(analyze(blocks), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
