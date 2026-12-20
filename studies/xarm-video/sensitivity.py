"""Repeat the pre-specified single-frame crossover with new assignments and initializations."""

from compute import D as out, np, json

y = np.genfromtxt(out / "labels.csv", delimiter=",", names=True, dtype=int)["labels"]
from compute import table
import sys


def run():
    from fit import fit, torch
    from splits import design

    X = torch.from_numpy(np.load(out / "logreg.npy"))
    with open(out / "sensitivity.jsonl", "w") as fp:
        for seed in [3, 4, 5]:
            partition = 20261217 + seed
            for s in design(partition):
                if s["name"][0] not in "ab":
                    continue
                r = fit(X, "logreg", s, seed, save_last=True)
                r.update(assignment=partition, ids=s["test"], seen=s["exposed"])
                fp.write(json.dumps(r) + "\n")
                fp.flush()
            print(seed, "done", flush=True)


def check(write=True):
    data = [json.loads(line) for line in open(out / "sensitivity.jsonl")]
    assert len(data) == 60
    rows = []
    for seed in [3, 4, 5]:
        parts = [r for r in data if r["seed"] == seed]
        assert len(parts) == 20
        for ck, key in [("best_validation", "prob"), ("epoch_30", "last_prob")]:
            a = {}
            b = {}
            for s in parts:
                for i, p in zip(s["ids"], s[key]):
                    x = a if i in s["seen"] else b
                    assert i not in x and 0 <= p <= 1
                    x[i] = int((p >= 0.5) == y[i])
            assert a.keys() == b.keys() and len(a) == 798
            rows.append(
                dict(
                    seed=seed,
                    assignment=20261217 + seed,
                    checkpoint=ck,
                    seen_correct=sum(a.values()),
                    unseen_correct=sum(b.values()),
                    n=len(a),
                    delta=(sum(a.values()) - sum(b.values())) / len(a),
                )
            )
    if write:
        table(out / "sensitivity.csv", rows)
        for r in rows:
            print(r)
    else:
        import csv

        with open(out / "sensitivity.csv") as fp:
            saved = list(csv.DictReader(fp))
        assert len(saved) == len(rows)
        for a, b in zip(saved, rows):
            assert all(str(v) == a[k] for k, v in b.items())


if __name__ == "__main__":
    if "--check" not in sys.argv:
        run()
    check()
