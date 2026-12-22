"""Exploratory after seeing the label scores. Prioritize mistakes of the TF-IDF classifier."""

import json
from pathlib import Path

import numpy as np
from evaluate import fit, folds, get, lexical, matrices, rule
from sklearn.preprocessing import normalize


def budget_hits(risk, miss, slots):
    """Expected hits with a uniformly random order within the last tie."""
    edge = np.sort(risk)[-slots]
    take = risk > edge
    return float(sum(miss[take]) + (slots - sum(take)) * miss[risk == edge].mean())


def run(name):
    rows = [r for r in get(name, "masked") if r.get("domain") != "sim"]
    text = np.asarray([r["x"] for r in rows])
    cats = sorted(set(r["label"] for r in rows))
    y = np.array([cats.index(r["label"]) for r in rows])
    features = {
        m: normalize(x)
        for m, x in matrices(name, rows).items()
        if m in ("uce", "dense")
    }
    out = {}
    for task, tr, te in folds(rows):
        a, b = lexical(text[tr], text[te])
        base = fit(a, b, y[tr])
        pred = base.argmax(1)
        miss = pred != y[te]
        ordered = np.sort(base, axis=1)
        scores = {
            "random": np.zeros(len(te)),
            "margin": ordered[:, -2] - ordered[:, -1],
            "keyword_disagreement": (
                pred != [cats.index(rule(name, t)) for t in text[te]]
            ).astype(float),
        }
        for m, x in features.items():
            p = fit(x[tr], x[te], y[tr])
            scores[m + "_disagreement"] = (p.argmax(1) != pred).astype(float)
            scores[m + "_doubt"] = 1 - p[np.arange(len(te)), pred]
        for frac in (0.1, 0.2):
            k = int(np.ceil(frac * len(te)))
            z = out.setdefault(
                str(frac),
                dict(total=0, mistakes=0, slots=0, expected_found={}, tasks={}),
            )
            z["slots"] += k
            z["total"] += len(te)
            z["mistakes"] += int(miss.sum())
            hits = {m: budget_hits(x, miss, k) for m, x in scores.items()}
            z["tasks"][task] = {
                "total": len(te),
                "mistakes": int(miss.sum()),
                "slots": k,
                "expected_found": hits,
            }
            for m, h in hits.items():
                z["expected_found"][m] = h + z["expected_found"].get(m, 0.0)
    return out


if __name__ == "__main__":
    answers = {name: run(name) for name in ["records", "vifailback"]}
    Path("results/review.json").write_text(json.dumps(answers, indent=2) + "\n")
    for name, d in answers.items():
        for frac, r in d.items():
            print(
                name,
                frac,
                r["slots"],
                r["mistakes"],
                {k: round(v, 1) for k, v in r["expected_found"].items()},
            )
