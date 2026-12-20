"""Recount predictions and create derived tables. No video downloads or training required."""

if not __debug__:
    raise SystemExit(
        "Run with Python assertions enabled. Remove -O and unset PYTHONOPTIMIZE."
    )
import csv, json, sys, math, statistics
from pathlib import Path
import numpy as np

D = Path("run")


def metrics(y, p):
    assert len(y) == len(p) and len(y) > 0
    p = np.array(p)
    y = np.array(y)
    assert np.isfinite(p).all() and np.min(p) >= 0 and np.max(p) <= 1
    pred = p >= 0.5
    acc = (pred == y).mean()
    tp = (pred * y).sum()
    loss = math.fsum(
        -math.log(max(min(float(q), 1.0), 1e-15)) for q in np.where(y, p, 1 - p)
    ) / len(y)
    return dict(
        n=len(y),
        correct=int(sum(pred == y)),
        accuracy=float(acc),
        f1=float(2 * tp / (pred.sum() + y.sum())),
        log_loss=float(loss),
    )


def avg(rows, k="accuracy"):
    return statistics.mean(r[k] for r in rows)


def grouped(t):
    return dict(
        acc=avg(t),
        f1=avg(t, "f1"),
        by_seed=[r["accuracy"] for r in t],
        correct=[int(r["correct"]) for r in t],
        n=int(t[0]["n"]),
    )


def readlines(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def table(path, rows):
    with path.open("w", newline="") as file:
        w = csv.DictWriter(file, lineterminator="\n", fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summarize(kind):
    y = np.genfromtxt(D / "labels.csv", delimiter=",", names=True, dtype=int)["labels"]
    cases = json.load(open(D / "partitions.json"))
    spec = {d["name"]: d for d in cases}
    results = readlines(D / (kind + ".jsonl"))
    fixed = readlines(D / (kind + "-fixed.jsonl"))
    assert len(results) == 99 and len(fixed) == 3
    allsets = {}
    fstats = []
    for r in results + fixed:
        name = r["case"]
        seed = r["seed"]
        s = r.get("splits") or spec[name]
        ids = np.array(s["test"])
        p = np.array(r["prob"])
        rec = metrics(y[ids], p)
        assert seed in range(3) and 0 <= r["best_epoch"] <= 29
        assert (
            abs(r["accuracy"] - rec["accuracy"]) < 1e-10
            and abs(r["f1"] - rec["f1"]) < 1e-10
        )
        assert len(s["train"]) == (640 if name == "single42" else 1280)
        if name != "combined42":
            assert not set(s["train"]) & set(s["val"]) and not set(s["val"]) & set(ids)
            assert set(s["train"]) & set(ids) == set(s.get("exposed", []))
        if name == "fixed_exam":
            assert list(ids) == spec["combined42"]["test"] and len(set(ids)) == 154
            assert len(set(s["train"])) == 508 and len(set(s["val"])) == 138
            unique_idx = np.unique(ids, return_index=True)[1]
            u = metrics(y[ids[unique_idx]], p[unique_idx])
            assert abs(u["accuracy"] - r["accuracy_distinct"]) < 1e-10
            allsets["fixed_distinct", seed] = (u, None)
        allsets[name, seed] = (rec, p)
        fstats.append(
            dict(
                model=kind,
                case=name,
                seed=seed,
                train_unique=len(set(s["train"])),
                test_unique=len(set(ids)),
                test_rows_seen=sum(int(t in set(s["train"])) for t in ids),
                epoch=r["best_epoch"] + 1,
                **rec,
            )
        )
    table(D / (kind + "-fits.csv"), fstats)
    main = {
        key: grouped([allsets[key, z][0] for z in range(3)])
        for key in [
            "combined42",
            "single42",
            "grouped42",
            "fixed_exam",
            "fixed_distinct",
        ]
    }
    records = []
    cc = []
    folds = []
    for f in range(10):
        a, b = "a" + str(f), "b" + str(f)
        t = spec[a]["test"]
        n = len(t) // 2
        sc = spec[f"clean{f}"]
        assert (
            t == spec[b]["test"]
            and len(t) == 2 * n
            and spec[a]["val"] == spec[b]["val"] == sc["val"]
        )
        assert spec[a]["exposed"] == t[:n] and spec[b]["exposed"] == t[n:]
        assert set(t).issubset(sc["test"])
        for z in range(3):
            r0, p0 = allsets[f"clean{f}", z]
            cc.append((f, z, r0))
            pa, pb = allsets[a, z][1], allsets[b, z][1]
            ps = np.r_[pa[:n], pb[n:]]
            pu = np.r_[pb[:n], pa[n:]]
            for i, s, u in zip(t, ps, pu):
                records.append(
                    dict(
                        fold=f,
                        seed=z,
                        clip=i,
                        label=int(y[i]),
                        prob_seen=s,
                        prob_unseen=u,
                    )
                )
    assert len(records) == 2394
    for z in range(3):
        assert len(set(r["clip"] for r in records if r["seed"] == z)) == 798
    assert sorted(v for f in range(10) for v in spec["clean" + str(f)]["test"]) == list(
        range(800)
    )
    table(D / (kind + "-paired.csv"), records)

    def effect(R):
        target = np.array([r["label"] for r in R])
        ps = np.array([r["prob_seen"] for r in R])
        pu = np.array([r["prob_unseen"] for r in R])
        fs = metrics(target, ps)
        fu = metrics(target, pu)
        a = (ps >= 0.5) == target
        b = (pu >= 0.5) == target
        return dict(
            n=len(R),
            seen=fs["accuracy"],
            unseen=fu["accuracy"],
            delta=fs["accuracy"] - fu["accuracy"],
            gain=int((a & ~b).sum()),
            loss=int((~a & b).sum()),
            both=int((a & b).sum()),
            neither=int((~a & ~b).sum()),
            seen_logloss=fs["log_loss"],
            unseen_logloss=fu["log_loss"],
        )

    for f in range(10):
        folds.append(
            dict(
                fold=f,
                clean=avg([r for fj, z, r in cc if fj == f]),
                **effect([r for r in records if r["fold"] == f]),
            )
        )
    table(D / (kind + "-folds.csv"), folds)
    main["clean10"] = dict(
        acc=avg(folds, "clean"),
        fold_range=[min(r["clean"] for r in folds), max(r["clean"] for r in folds)],
        by_seed=[avg([r for f, z, r in cc if z == i]) for i in range(3)],
    )
    pairs = effect(records)
    pairs["positive_folds"] = sum(e["gain"] > e["loss"] for e in folds)
    pairs["tied_folds"] = sum(e["gain"] == e["loss"] for e in folds)
    pairs["by_seed"] = [
        effect([r for r in records if r["seed"] == z])["delta"] for z in range(3)
    ]
    pairs["range"] = [min(r["delta"] for r in folds), max(r["delta"] for r in folds)]
    main["paired"] = pairs
    (D / (kind + "-metrics.json")).write_text(json.dumps(main, indent=2) + "\n")
    print(kind, json.dumps(main, indent=2))


def archival():
    with open(D / "archived.csv") as stream:
        records = list(csv.DictReader(stream))
    names = sorted(set(r["model"] for r in records))
    assert len(names) == 20 and len(records) == 120
    means = []
    for name in names:
        c, p = (
            [r for r in records if r["model"] == name and r["dataset"] == ds]
            for ds in ("combo", "push")
        )
        assert len(c) == len(p) == 3
        a, b = [
            sum(int(r["correct"]) for r in rows) / sum(int(r["n"]) for r in rows)
            for rows in (c, p)
        ]
        seen = sum(int(r["correct_in_train"]) for r in c) / 396
        novel = sum(int(r["correct_other"]) for r in c) / 84
        means.append(
            dict(
                model=name,
                combined=a,
                single=b,
                difference=a - b,
                combined_seen=seen,
                combined_other=novel,
            )
        )
    table(D / "archive-summary.csv", means)
    print(
        "archived",
        len(means),
        "models, combined score higher",
        sum(r["difference"] > 0 for r in means),
        "range",
        min(r["difference"] for r in means),
        max(r["difference"] for r in means),
    )


if __name__ == "__main__":
    archival()
    for k in sys.argv[1:] or ("logreg", "avgpool", "latepool"):
        summarize(k)
