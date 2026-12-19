"""Recount the stored results without a neural network or internet access."""

if not __debug__:
    raise SystemExit(
        "Run with Python assertions enabled. Remove -O and unset PYTHONOPTIMIZE."
    )
import json, csv, sys
from pathlib import Path
from collections import Counter
import numpy as np

root = Path("run")
labels = np.genfromtxt(root / "labels.csv", delimiter=",", names=True, dtype=int)
Y = labels["labels"]
L = labels["length"]
assert Y.shape == (800,) and Y.sum() == 389
assert (L == 50).sum() == 587 and (L == 25).sum() == 213


def err(a, b):
    assert abs(float(a) - float(b)) < 1e-10, (a, b)


def ndjson(name):
    return [json.loads(l) for l in (root / name).read_text().splitlines()]


spec = json.load(open(root / "partitions.json"))
S = {r["name"]: r for r in spec}
assert len(S) == 33
for name, s in S.items():
    train = set(s["train"])
    v = set(s["val"])
    t = set(s["test"])
    if name == "combined42":
        assert len(train) == 772 and len(t) == len(v) == 154
        assert sum(x in train for x in s["test"]) == 132
        assert sum(x in v for x in s["test"]) == 16
        assert sum(n == 2 for n in Counter(s["test"]).values()) == 6
        assert not train & t & v
        assert sum(x in train for x in s["val"]) == 132
    else:
        assert not train & v and not v & t
        assert train & t == set(s.get("exposed", []))
        assert len(t) == len(v) == 80 or name in ("a9", "b9")
        assert train | v | t == set(range(800)) or name in ("a9", "b9")
assert S["single42"]["train"] * 2 == S["grouped42"]["train"]
assert S["single42"]["test"] == S["grouped42"]["test"]
assert S["single42"]["val"] == S["grouped42"]["val"]
assert sorted(i for f in range(10) for i in S["clean" + str(f)]["test"]) == list(
    range(800)
)
for f in range(10):
    a, b = S["a" + str(f)], S["b" + str(f)]
    assert a["test"] == b["test"] and a["val"] == b["val"]
    assert set(a["exposed"]).isdisjoint(b["exposed"])
    assert set(a["exposed"] + b["exposed"]) == set(a["test"])
    assert len(set(a["train"])) == len(set(b["train"])) == 640 + len(a["exposed"])
    assert np.array_equal(Y[a["train"]], Y[b["train"]])
    assert np.array_equal(L[a["train"]], L[b["train"]])
    assert sum(i != j for i, j in zip(a["train"], b["train"])) == len(a["exposed"])
arch = list(csv.DictReader(open(root / "archived.csv")))
assert len(arch) == 120
for r in arch:
    err(int(r["correct"]) / int(r["n"]), r["accuracy"])
for m, c, p in [
    ("logreg", 418, 188),
    ("avgpool", 413, 201),
    ("sampling_last", 428, 200),
]:
    for d, total in [("combo", c), ("push", p)]:
        assert (
            sum(
                int(r["correct"]) for r in arch if r["model"] == m and r["dataset"] == d
            )
            == total
        )
print(
    "Verified 120 archived scores, 800 unique groups, 33 split plans and all matched swaps."
)
for m in sys.argv[1:] or ("logreg", "avgpool", "latepool"):
    fit = ndjson(m + ".jsonl") + ndjson(m + "-fixed.jsonl")
    assert len(fit) == 102 and len(set((r["case"], r["seed"]) for r in fit)) == 102
    pairs = {}
    seen = {}
    unseen = {}
    clean = {}
    fixed = []
    for r in fit:
        name = r["case"]
        s = r.get("splits") or S[name]
        tr = Counter(s["train"])
        ts = s["test"]
        seed = r["seed"]
        assert len(ts) == len(r["prob"]) and seed in (0, 1, 2)
        assert r["model"] == m
        hit = []
        if name == "fixed_exam":
            assert ts == S["combined42"]["test"] and len(tr) == 508
            assert (
                not set(tr) & set(ts)
                and not set(tr) & set(s["val"])
                and not set(ts) & set(s["val"])
            )
            assert sum(tr.values()) == 1280 and len(s["val"]) == 138
            assert np.array_equal(Y[S["combined42"]["train"]], Y[s["train"]])
            assert np.array_equal(L[S["combined42"]["train"]], L[s["train"]])
        for i, q in zip(ts, r["prob"]):
            assert 0 <= q <= 1
            key = (seed, i)
            ok = int(int(q >= 0.5) == int(Y[i]))
            hit.append(ok)
            if name.startswith(("a", "b")):
                store = seen if tr[i] else unseen
                assert tr[i] <= 1 and key not in store
                store[key] = ok
                pairs[key, bool(tr[i])] = q
            if name.startswith("clean"):
                assert key not in clean
                clean[key] = ok
        err(sum(hit) / len(hit), r["accuracy"])
        if name == "fixed_exam":
            z = dict(zip(ts, hit))
            err(sum(z.values()) / len(z), r["accuracy_distinct"])
            fixed.append(r["accuracy"])
    assert (
        len(seen) == len(unseen) == 2394
        and seen.keys() == unseen.keys()
        and len(clean) == 2400
    )
    with (root / (m + "-paired.csv")).open() as stream:
        keys = set()
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["clip"])
            assert key not in keys
            keys.add(key)
            assert float(row["prob_seen"]) == pairs[key, True]
            assert float(row["prob_unseen"]) == pairs[key, False]
            assert int(row["label"]) == Y[key[1]]
            assert key[1] in S["a" + row["fold"]]["test"]
        assert keys == seen.keys()
    metrics = json.load(open(root / (m + "-metrics.json")))
    err(sum(fixed) / 3, metrics["fixed_exam"]["acc"])
    err(sum(clean.values()) / 2400, metrics["clean10"]["acc"])
    err(sum(seen.values()) / 2394, metrics["paired"]["seen"])
    err(sum(unseen.values()) / 2394, metrics["paired"]["unseen"])
    assert sum(seen[i] > unseen[i] for i in seen) == metrics["paired"]["gain"]
    assert sum(seen[i] < unseen[i] for i in seen) == metrics["paired"]["loss"]
    for n in ("combined42", "single42", "grouped42"):
        err(sum(r["accuracy"] for r in fit if r["case"] == n) / 3, metrics[n]["acc"])
    print(
        "Verified",
        m,
        "102 fits, 800 held-out clips, 798 matched clips, 3 training seeds.",
    )
import sensitivity

sensitivity.check(write=False)
print("Verified 60 additional fits across three assignments.")
