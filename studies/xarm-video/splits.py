"""Construct split manifests before fitting models. Each integer is a source clip index."""

import random, json
from collections import Counter
from audit import split, out, y, np

lengths = np.genfromtxt(out / "labels.csv", delimiter=",", names=True, dtype=int)[
    "length"
]


def design(partition=20261219):
    cases = []

    def add(name, tr, va, te, **kw):
        if name.startswith(("clean", "single", "grouped")):
            assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        cases.append(dict(name=name, train=tr, val=va, test=te, **kw))

    for ds in ("combo", "push"):
        s = split(ds)
        fields = [[i % 800 for i in s[part]] for part in ["train", "val", "test"]]
        add("combined42" if ds == "combo" else "single42", *fields)
        if ds == "push":
            add("grouped42", fields[0] * 2, fields[1], fields[2])
    rng = random.Random(partition)
    # Consecutive pairs are assigned together so the counterfactual swaps have
    # the same label and video length in each batch, even on different epochs.
    pairs = []
    extra = []
    for l in (25, 50):
        for label in (0, 1):
            ids = [i for i in range(800) if lengths[i] == l and y[i] == label]
            rng.shuffle(ids)
            if len(ids) % 2:
                extra.append(ids.pop())
            pairs += list(zip(ids[::2], ids[1::2]))
    assert len(pairs) == 399 and len(extra) == 2
    folds = [
        sorted([i for t in pairs[f::10] for i in t] + (extra if f == 9 else []))
        for f in range(10)
    ]
    assert sorted(i for row in folds for i in row) == list(range(800))
    for f in range(10):
        test = folds[f]
        val = folds[(f + 1) % 10]
        train = sorted(set(range(800)) - set(test) - set(val))
        assert len(train) == 640 and len(test) == len(val) == 80
        add(f"clean{f}", train * 2, val, test)
        eligible = set(train)
        a, b = map(list, zip(*pairs[f::10]))
        left = train * 2
        right = train * 2
        for i, j in zip(a, b):
            choices = [
                r
                for r in range(640, 1280)
                if left[r] in eligible
                and lengths[left[r]] == lengths[i]
                and y[left[r]] == y[i]
            ]
            k = rng.choice(choices)
            left[k], right[k] = i, j
        assert np.array_equal(y[left], y[right]) and np.array_equal(
            lengths[left], lengths[right]
        )
        for tag, training, exposed, other in [("a", left, a, b), ("b", right, b, a)]:
            c = Counter(training)
            assert (
                not set(training) & set(val)
                and all(c[x] == 1 for x in exposed)
                and not set(other) & set(training)
            )
            assert len(set(training)) == 640 + len(a)
            add(f"{tag}{f}", training, val, a + b, exposed=exposed)
    assert len(cases) == 33
    return cases


if __name__ == "__main__":
    cases = design()
    (out / "partitions.json").write_text(json.dumps(cases))
    print(
        [
            (
                d["name"],
                len(d["train"]),
                len(set(d["train"])),
                len(d["val"]),
                len(d["test"]),
            )
            for d in cases[:6]
        ]
    )
