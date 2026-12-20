"""Reconstruct the archived single and combined evaluations from predictions."""

if not __debug__:
    raise SystemExit(
        "Run with Python assertions enabled. Remove -O and unset PYTHONOPTIMIZE."
    )
import sys, json, csv
import numpy as np
from pathlib import Path

sys.path.insert(0, "orig")
from src.dataset import load_episodes, stratified_split

root = Path("orig/results")
out = Path("run")
y = np.genfromtxt(out / "labels.csv", delimiter=",", names=True, dtype=int)["labels"]


def scores(target, prob):
    pred = prob >= 0.5
    tp = int((pred & (target == 1)).sum())
    fp = int((pred & (target == 0)).sum())
    fn = int((~pred & (target == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return float((pred == target).mean()), f1


def split(name):
    return stratified_split(
        load_episodes(str(root / ("xarm_" + name) / "meta")), seed=42
    )


def audit():
    records = []
    for ds in ("combo", "push"):
        base = root / ("xarm_" + ds)
        sp = split(ds)
        train, valid, test = [np.array(sp[x]) % 800 for x in ("train", "val", "test")]
        familiar = np.isin(test, train)
        print(
            ds,
            "unique train/val/test",
            *[len(set(x)) for x in [train, valid, test]],
            "shared test rows",
            sum(familiar),
            "test vs val",
            sum(np.isin(test, valid)),
            "val vs train",
            sum(np.isin(valid, train)),
        )
        assert sum(familiar) == (132 if ds == "combo" else 0)
        for path in sorted(base.glob("*_preds.npz")):
            name = path.name[:-10]
            p = np.load(path, allow_pickle=False)
            r = json.load(open(base / (name + "_result.json")))
            assert np.array_equal(p["test_ids"], sp["test"]) and np.array_equal(
                p["y_true"], y[test]
            )
            prob = p["y_prob"]
            assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
            a, f = scores(y[test], prob)
            assert abs(a - r["test_acc"]) < 1e-9 and abs(f - r["test_f1"]) < 1e-9
            correct = (prob >= 0.5) == y[test]
            records.append(
                dict(
                    dataset=ds,
                    model=name[:-3],
                    seed=name[-1],
                    accuracy=a,
                    f1=f,
                    n=len(test),
                    correct=int(correct.sum()),
                    in_train=int(familiar.sum()),
                    correct_in_train=int(correct[familiar].sum()),
                    correct_other=int(correct[~familiar].sum()),
                )
            )
    assert len(records) == 120
    with open(out / "archived.csv", "w", newline="") as file:
        w = csv.DictWriter(file, lineterminator="\n", fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for name in ["logreg", "avgpool", "sampling_last"]:
        for ds in ("combo", "push"):
            sel = [r for r in records if r["model"] == name and r["dataset"] == ds]
            print(
                name,
                ds,
                "correct:",
                [r["correct"] for r in sel],
                "acc",
                np.mean([r["accuracy"] for r in sel]),
                "f1",
                np.mean([r["f1"] for r in sel]),
            )


if __name__ == "__main__":
    audit()
