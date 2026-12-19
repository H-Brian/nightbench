"""Commit recommendations and all comparison sets without evaluating any controller."""

from pathlib import Path
import json, hashlib, urllib.request
from bank import *
from learn import demos
from recommend import plan

SOURCE = "https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm/resolve/cec436ea9b8d585769331aeb5d25ff062767164b/data/chunk-000/file-000.parquet"
SHA = "993ef6690d1bbc55a13281cd2b52cf1eaaf1960e243421d3341a87503596c6b6"
METHODS = ("before", "gap", "fixed", "random")


def source():
    p = Path("original.parquet")
    if not p.exists():
        with urllib.request.urlopen(SOURCE, timeout=90) as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Wrong data")
        p.write_bytes(data)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SHA:
        raise ValueError("Source file mismatch")
    return list(demos())


def rows(vals):
    return {int(i): float(r) for i, x, y, r in vals if LOW <= r <= HIGH}


def setup(radii, order):
    order = list(map(int, order))
    original = order[:8]
    first = [radii[k] for k in original]
    out = {"before": original, "random": original + order[8:12], "targets": {}}
    for mode in ("gap", "fixed"):
        goals = plan(first, LOW, HIGH, 4, mode)
        ids = original.copy()
        for choice in goals:
            goal = choice["target_cm"]
            ids.append(
                min(
                    (i for i in order[8:] if i not in ids),
                    key=lambda i: (abs(radii[i] - goal), i),
                )
            )
        out[mode] = ids
        out["targets"][mode] = [q["target_cm"] for q in goals]
    out["cm"] = {str(i): radii[i] for i in sorted({i for m in METHODS for i in out[m]})}
    return out


def design():
    blocks = np.load("bank.npy", allow_pickle=False).reshape(BLOCKS, PER, 4)
    ds = source()
    archived = {d["ep"]: 100 * d["r"] for d in ds}
    rng = np.random.default_rng(736211)
    blocks_live = []
    blocks_old = []
    for pool in blocks:
        eligible = rows(pool)
        blocks_live.append(setup(eligible, sorted(eligible)))
        blocks_old.append(setup(archived, rng.permutation(len(ds))))
    return dict(new=blocks_live, archive=blocks_old)


if __name__ == "__main__":
    body = json.dumps(design(), indent=1, allow_nan=False) + "\n"
    p = Path("choices.json")
    if p.exists():
        if p.read_text() != body:
            raise ValueError("Unexpected changes in planned choices")
    else:
        p.write_text(body)
    print("Choices saved for", BLOCKS, "starters per experiment")
