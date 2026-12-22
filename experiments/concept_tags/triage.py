"""Offline pilot. Prioritize uncertain predictions about notes. Never change a label."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def rank(ref, unlabeled):
    """Reference has text and label. Unlabeled has id and text. Do not look at any other field."""
    if not ref or not unlabeled:
        raise ValueError("Provide both reference notes and notes to inspect")
    for r in [*ref, *unlabeled]:
        if not isinstance(r["text"], str) or not r["text"].strip():
            raise ValueError("Expected nonempty text")
    ids = [str(r["id"]) for r in unlabeled]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate review ID")
    if len(set(row["label"] for row in ref)) < 2:
        raise ValueError("Need two or more reference categories")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    x = vectorizer.fit_transform([r["text"] for r in ref])
    test = vectorizer.transform([r["text"] for r in unlabeled])
    model = LogisticRegression(C=10, class_weight="balanced", max_iter=1000, tol=1e-7)
    model.fit(x, [r["label"] for r in ref])
    p = model.predict_proba(test)
    empty = test.getnnz(axis=1) == 0
    outputs = []
    for i, row in enumerate(p):
        a, b = np.argsort(-row, kind="stable")[:2]
        outputs.append(
            dict(
                id=ids[i],
                suggested=None if empty[i] else str(model.classes_[a]),
                alternate=None if empty[i] else str(model.classes_[b]),
                gap=None if empty[i] else float(row[a] - row[b]),
                no_shared_words=bool(empty[i]),
            )
        )
    return sorted(
        outputs, key=lambda r: (-1 if r["no_shared_words"] else r["gap"], r["id"])
    )


def read(path):
    return [
        json.loads(x)
        for x in Path(path).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("incoming")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    for item in rank(read(args.reference), read(args.incoming))[: args.limit]:
        print(json.dumps(item))
