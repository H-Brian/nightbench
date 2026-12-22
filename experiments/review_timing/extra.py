"""Supplementary checks on the same pictures. No independent new attempts."""

import json

import numpy as np

from compare import MODELS, OUT, C, apply, contrast
from recount import consensus, ranked


def history(b):
    original = json.loads(str(b["rows"]))
    old = [dict(r, y=1) if r["idx"] in [29, 30] else r for r in original]
    assert [r["idx"] for r in original if r["idx"] in [29, 30] and not r["y"]] == [
        29,
        30,
    ]
    results = apply("bowls", dict(b, rows=json.dumps(old)))
    queue = [r for r in results["episodes"] if r["y"]]
    assert len(queue) == 46
    flags = {}
    for m in queue[0]["scores"]:
        ids = [r["idx"] for r in ranked(queue, m)]
        negative = [r["idx"] for r in queue if r["scores"][m] < 0]
        flags[m] = dict(
            order=ids,
            first_five=ids[:5],
            ranks=[ids.index(i) + 1 for i in (29, 30)],
            flags=sorted(negative),
        )
    for m in [["color", "dinov2"], ["rgb", "dinov2"], ["color", "tinyclip"]]:
        flags["+".join(m)] = {
            "flags": sorted(r["idx"] for r in queue if consensus(r, m) < 0)
        }
    return flags


def shots(p):
    rows = json.loads(str(p["rows"]))
    y = np.array([r["y"] for r in rows])
    ref = np.array([r["split"] == "ref" for r in rows])
    test = np.where(~ref)[0]
    assert len(test) == ref.sum() == 44
    rng = np.random.default_rng(20261222)
    bank = {
        **{m: p[m][:, 1] for m in MODELS},
        "rgb_change": p["rgb"][:, 1] - p["rgb"][:, 0],
    }
    summary = {}
    for n in [1, 3, 6, 12]:
        counts = {m: [] for m in bank}
        for rep in range(100):
            train = np.concatenate(
                [
                    rng.choice(np.where(ref & (y == c))[0], n, replace=False)
                    for c in (0, 1)
                ]
            )
            assert not set(train) & set(test)
            for m, f in bank.items():
                margin = contrast(f, y, train, test)
                counts[m].append(
                    [
                        int(sum((y[test] == 0) & (margin >= 0))),
                        int(sum((y[test] == 1) & (margin <= 0))),
                    ]
                )
        result = {}
        for m, values in counts.items():
            a = np.array(values)
            errors = a.sum(1)
            result[m] = dict(
                min=int(min(errors)),
                median=float(np.median(errors)),
                max=int(max(errors)),
                perfect=int(sum(errors == 0)),
                misses_false_flags=values,
            )
        summary[str(n)] = result
    return summary


if __name__ == "__main__":
    out = {
        "old_labels": history(dict(np.load(C / "bowls.npz"))),
        "pen_references": shots(dict(np.load(C / "pens.npz"))),
    }
    (OUT / "extra.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in [
        "color",
        "rgb",
        "dinov2",
        "tinyclip",
        "zero_shot",
        "color+dinov2",
        "color+tinyclip",
        "rgb+dinov2",
    ]:
        print(k, out["old_labels"][k])
    for n, q in out["pen_references"].items():
        print(
            n,
            {
                m: tuple(v[k] for k in ["min", "median", "max", "perfect"])
                for m, v in q.items()
            },
        )
