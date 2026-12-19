"""Exploratory check. Preserve the exact original test, training schedule and slot labels.
Reserve all test videos first. Reserve any other video on the original validation list.
Reallocate removed training slots evenly within their original label and frame-count stratum.
"""

from fit import fit, torch, out, np, y, json
import random
import sys
from collections import defaultdict

if __name__ == "__main__":
    model = sys.argv[1]
    X = torch.from_numpy(np.load(out / (model + ".npy")))
    length = np.genfromtxt(out / "labels.csv", delimiter=",", names=True, dtype=int)[
        "length"
    ]
    s = json.load(open(out / "partitions.json"))[0]
    assert s["name"] == "combined42"
    val = sorted(set(s["val"]) - set(s["test"]))
    test = list(s["test"])
    eligible = sorted(set(s["train"]) - set(val) - set(test))
    assert (len(eligible), len(val), len(set(test))) == (508, 138, 154)

    def key(i):
        return int(length[i]), int(y[i])

    with open(out / (model + "-fixed.jsonl"), "w") as fp:
        for seed in range(3):
            rng = random.Random(20261219 + seed)
            pool = defaultdict(list)
            for i in eligible:
                pool[key(i)].append(i)
            for stratum in pool.values():
                rng.shuffle(stratum)
            tr = [i if i in eligible else pool[key(i)].pop() for i in s["train"]]
            assert set(tr) == set(eligible) and np.array_equal(y[tr], y[s["train"]])
            assert np.array_equal(length[tr], length[s["train"]])
            p = dict(name="fixed_exam", train=tr, val=val, test=test)
            result = fit(X, model, p, seed)
            _, ids = np.unique(test, return_index=True)
            result["accuracy_distinct"] = float(
                (
                    (np.array(result["prob"])[ids] >= 0.5) == y[np.array(test)[ids]]
                ).mean()
            )
            result["splits"] = p
            fp.write(json.dumps(result) + "\n")
            fp.flush()
            print(
                model, seed, result["accuracy"], result["accuracy_distinct"], flush=True
            )
