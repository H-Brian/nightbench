"""Exploratory. Select one cue per label on real annotations, then freeze and test on simulation notes."""

import csv
import json

import numpy as np
from evaluate import Path, folds, get, matrices
from sklearn.feature_extraction.text import CountVectorizer


def select(X, y, min_n=10):
    # Pearson phi for two binary variables. Use train rows only. Discard almost constants.
    a = np.asarray(X.sum(axis=0)).ravel().astype(float)
    b = y.sum()
    ab = np.asarray(X.T @ y.astype(float)).ravel()
    n = len(y)
    w = (a >= min_n) & (n - a >= min_n)
    score = np.full(a.shape, -np.inf)
    score[w] = (n * ab[w] - a[w] * b) / np.sqrt(a[w] * (n - a[w]) * b * (n - b))
    if (score > 0).any():
        return int(score.argmax())
    return None


def counts(X, idx, y):
    v = X[:, idx].toarray().ravel() > 0 if idx is not None else np.zeros(len(y), bool)
    return dict(
        hits=int(sum(y & v)), flagged=int(v.sum()), possible=int(y.sum()), n=len(y)
    )


def run():
    rows = get("records", "masked")
    y = np.asarray([r["label"] for r in rows])
    _, tr, te = next(folds(rows, True))
    X = matrices("records", rows)["uce"]
    with open("model/labels.csv") as f:
        labels = {int(x["concept_id"]): x["label"] for x in csv.DictReader(f)}
    vectorizer = CountVectorizer(binary=True)
    vectorizer.fit([rows[t]["x"] for t in tr])
    M = vectorizer.transform([r["x"] for r in rows])
    terms = vectorizer.get_feature_names_out()
    out = {}
    for c in sorted(set(y)):
        out[c] = {}
        for k, F, d in [("uce", X, labels), ("word", M, terms)]:
            j = select(F[tr], y[tr] == c)
            out[c][k] = dict(
                cue=d[j] if j is not None else None,
                index=j,
                real=counts(F[tr], j, y[tr] == c),
                sim=counts(F[te], j, y[te] == c),
            )
    Path("results/cues.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, z in out.items():
        print(
            k,
            [
                (a, v["cue"], v["real"]["hits"], v["real"]["flagged"], v["sim"])
                for a, v in z.items()
            ],
        )


if __name__ == "__main__":
    run()
