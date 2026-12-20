"""Compare CPU refits directly with the original published predictions, if downloaded."""

if not __debug__:
    raise SystemExit(
        "Run with Python assertions enabled. Remove -O and unset PYTHONOPTIMIZE."
    )
from audit import root, out, np, json
from compute import table, readlines


def compare(k):
    rows = []
    for r in readlines(out / (k + ".jsonl")):
        if r["case"] not in ("single42", "combined42"):
            continue
        ds = "combo" if r["case"] == "combined42" else "push"
        n = k + "_s" + str(r["seed"])
        p = root / ("xarm_" + ds)
        ref = np.load(p / (n + "_preds.npz"), allow_pickle=False)
        rr = json.load(open(p / (n + "_result.json")))
        pred = np.array(r["prob"])
        old = ref["y_prob"].astype(float)
        rows.append(
            dict(
                model=k,
                dataset=ds,
                seed=r["seed"],
                n=len(old),
                archived_acc=rr["test_acc"],
                retrained_acc=r["accuracy"],
                decision_changes=int(((pred >= 0.5) != (old >= 0.5)).sum()),
                mean_abs_probability_difference=float(abs(pred - old).mean()),
                published_best_epoch=1
                + max(rr["history"], key=lambda t: t["val_f1"])["epoch"],
                cpu_best_epoch=1 + r["best_epoch"],
            )
        )
    assert len(rows) == 6
    table(out / (k + "-agreement.csv"), rows)
    print(
        k,
        "decisions differing",
        sum(x["decision_changes"] for x in rows),
        "of",
        sum(x["n"] for x in rows),
    )


if __name__ == "__main__":
    import sys

    for model in sys.argv[1:] or ["logreg", "avgpool"]:
        compare(model)
