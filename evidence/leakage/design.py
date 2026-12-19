"""Matched assignments for all 206 PushT clips, independent of predictions."""

import csv
from pathlib import Path
from random import Random

SEEDS = (0, 1, 2)
ASSIGNMENTS = (20261219, 20261220)
MODELS = ("final", "average")


def clips():
    with Path("clips.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 206
    labels = [int(r["label"]) for r in rows]
    lengths = [int(r["frames"]) for r in rows]
    assert [int(r["clip"]) for r in rows] == list(range(206))
    assert (
        len(set(r["last_digest"] for r in rows))
        == len(set(r["eight_sequence_digest"] for r in rows))
        == 206
    )
    assert labels == [int(float(r["image_peak"]) >= 0.5) for r in rows]
    assert sum(labels) == 62
    assert all(float(r["alternative_peak"]) >= 0.5 for r in rows)
    return labels, lengths


def partitions(seed):
    rng = Random(seed)
    y, n = clips()
    pairs = []
    for label in (0, 1):
        ids = [i for i in range(len(y)) if y[i] == label]
        rng.shuffle(ids)
        ids.sort(key=n.__getitem__)
        chunk = [rng.sample([a, b], 2) for a, b in zip(ids[::2], ids[1::2])]
        rng.shuffle(chunk)
        pairs.extend(chunk)
    assert len(pairs) == 103
    folds = [pairs[j::10] for j in range(10)]

    def members(j):
        return [a for pair in folds[j] for a in pair]

    assert sorted(sum([members(j) for j in range(10)], [])) == list(range(206))
    out = []
    for j, block in enumerate(folds):
        test = members(j)
        valid = members((j + 1) % 10)
        train = sorted(set(range(len(y))) - set(test) - set(valid))
        eligible = set(train)
        a, b = train * 2, train * 2
        left, right = map(list, zip(*block))
        for i, k in block:
            assert y[i] == y[k]
            glist = [p for p, r in enumerate(train) if r in eligible and y[i] == y[r]]
            rng.shuffle(glist)
            idx = min(glist, key=lambda p: abs(2 * n[train[p]] - n[i] - n[k]))
            eligible.remove(train[idx])
            a[len(train) + idx] = i
            b[len(train) + idx] = k
        assert [y[t] for t in a] == [y[t] for t in b]
        for t, expose in zip([a, b], [left, right]):
            assert set(t) & set(test) == set(expose) and not set(t) & set(valid)
            assert all(t.count(i) == 1 for i in expose)
            assert len(set(t)) == len(train) + len(block)
        out.append(dict(fold=j, pairs=block, order=left + right, val=valid, A=a, B=b))
    return out
