"""Make held-out comparisons using only cached features plus declared grouping information."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
C = ROOT / "cache"
OUT = ROOT / "results"
MODELS = ("rgb", "mobilenet", "tinyclip", "dinov2")


def unit(x):
    x = x.astype(float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def contrast(f, y, ref, test):
    """Positive means closer to successes. Zero means no usable separation."""
    f = unit(f)
    mu = [unit(f[ref[y[ref] == i]].mean(0)) for i in [0, 1]]
    return f[test] @ (mu[1] - mu[0])


def length_score(length, y, ref, test):
    z = [np.median(length[ref[y[ref] == i]]) for i in [0, 1]]
    return np.abs(length[test] - z[0]) - np.abs(length[test] - z[1])


def splits(name, rows, omit):
    omit = set(omit)
    for task in sorted({r["task"] for r in rows}):
        ids = [
            j for j, r in enumerate(rows) if r["task"] == task and r["idx"] not in omit
        ]
        if name == "bowls":
            for group in sorted({rows[i]["group"] for i in ids}):
                yield (
                    task,
                    group,
                    [i for i in ids if rows[i]["group"] != group],
                    [i for i in ids if rows[i]["group"] == group],
                )
        else:
            yield (
                task,
                "test",
                [i for i in ids if rows[i]["split"] == "ref"],
                [i for i in ids if rows[i]["split"] == "test"],
            )


def apply(name, z, omit=(), end=1):
    rows = json.loads(str(z["rows"]))
    y = np.array([r["y"] for r in rows])
    n = np.array([r["n"] for r in rows])
    folds = []
    out = []
    for task, group, refs, tests in splits(name, rows, omit):
        spec = dict(
            task=task,
            group=group,
            reference=[rows[j]["idx"] for j in refs],
            test=[rows[j]["idx"] for j in tests],
        )
        folds.append(spec)
        if not refs:
            continue
        assert not {rows[j]["session"] for j in refs} & {
            rows[j]["session"] for j in tests
        }
        assert not {rows[j]["key"] for j in refs} & {rows[j]["key"] for j in tests}
        spec["same_end"] = len(
            {rows[j]["fingerprint"][end] for j in refs}
            & {rows[j]["fingerprint"][end] for j in tests}
        )
        spec["same_both"] = len(
            {tuple(rows[j]["fingerprint"][k] for k in (0, end)) for j in refs}
            & {tuple(rows[j]["fingerprint"][k] for k in (0, end)) for j in tests}
        )
        assert spec["same_both"] == 0
        ref, test = np.array(refs), np.array(tests)
        assert set(y[ref]) == {0, 1}
        scores = {"length": length_score(n, y, ref, test)}
        for m in MODELS:
            a = z[m]
            for suffix, f in [
                ("", a[:, end]),
                ("_start", a[:, 0]),
                ("_change", a[:, end] - a[:, 0]),
            ]:
                scores[m + suffix] = contrast(f, y, ref, test)
        if name == "bowls":
            scores["color"] = z["color"][test, end - 1, 0]
            prompt = z["tinyclip"][test, end] @ z["text"].T
            scores["zero_shot"] = prompt[:, 0] - prompt[:, 1:].max(1)
        for j, i in enumerate(tests):
            r = rows[i]
            item = {
                k: r[k]
                for k in [
                    "key",
                    "idx",
                    "task",
                    "y",
                    "policy",
                    "n",
                    "session",
                    "failure",
                    "reset",
                ]
                if k in r
            }
            item["fold"] = group
            item["scores"] = {k: round(float(v[j]), 10) for k, v in scores.items()}
            if name == "bowls":
                item["color_details"] = [
                    round(v, 5) for v in z["color"][i, end - 1, 1:]
                ]
            out.append(item)
    assert len({r["key"] for r in out}) == len(out)
    return dict(folds=folds, episodes=out)


def saved_arm(z):
    docs = {
        r["id"]: r
        for r in map(json.loads, (C / "arm" / "eval.jsonl").read_text().splitlines())
        if r["suite"] == "so101"
    }
    out = []
    for r in json.loads(str(z["rows"])):
        if r["split"] != "test":
            continue
        x = docs[r["key"]]
        assert int(x["label"] == "success") == r["y"]
        item = {k: r[k] for k in ("key", "idx", "task", "policy", "n", "y")}
        item["scores"] = {
            k: int(float(x["predictions"][k]) >= 0.5) * 2 - 1
            for k in ("RoboJev-27B", "open/robometer-4b")
            if x["predictions"].get(k) is not None
        }
        out.append(item)
    return dict(episodes=out)


def main(names):
    OUT.mkdir(exist_ok=True)
    for name in names:
        z = dict(np.load(C / (name + ".npz"), allow_pickle=False))
        studies = {name: apply(name, z)}
        if name == "bowls":
            studies["bowls_earlier"] = apply(name, z, end=2)
            studies["bowls_no_corrections"] = apply(name, z, omit=(29, 30))
            studies["bowls_no_demo"] = apply(name, z, omit=(0, 29, 30))
        if name == "pens":
            flipped = [
                dict(r, split="test" if r["split"] == "ref" else "ref")
                for r in json.loads(str(z["rows"]))
            ]
            studies["pens_reverse"] = apply(name, dict(z, rows=json.dumps(flipped)))
        if name == "arm":
            studies["arm_saved"] = saved_arm(z)
        for variant, result in studies.items():
            (OUT / (variant + ".json")).write_text(
                json.dumps(result, indent=1, allow_nan=False) + "\n"
            )
            print(
                variant,
                len(result["episodes"]),
                Counter(x["y"] for x in result["episodes"]),
            )


if __name__ == "__main__":
    main(sys.argv[1:] or ["bowls", "pens", "arm"])
