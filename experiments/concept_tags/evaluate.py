"""Local classification benchmark for matching written notes to published labels."""

import json
import re
from pathlib import Path

import numpy as np
from encode import digest, load
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
)
from sklearn.preprocessing import normalize

TASKS = ["position deviation", "grasping error", "orientation deviation"]
# Frozen short word lists. First matching rule wins. Last entry is the fallback.
RULES = {
    "records": [
        (
            "orientation deviation",
            r"orient|rotat|angle|tilt|twist|angular|sideways|perpendicular|parallel",
        ),
        (
            "grasping error",
            r"slip|grip strength|grip force|gripper (?:open|clos)|hold|release|drop|loos|grasping error|secure",
        ),
        ("position deviation", ".*"),
    ],
    "vifailback": [
        (
            "task planning",
            r"planning|sequence|wrong (?:object|item|order)|skipp|premature|step order|misunderst|incorrect order",
        ),
        (
            "gripper state",
            r"gripper state|open|clos|release|slip|grip force|drop|loos|tight|premature",
        ),
        ("gripper 6d-pose", ".*"),
    ],
    "guardian": [
        ("rotation", r"rotation|rotated|angle"),
        ("slip", r"slipped|slipping|slip "),
        ("wrong_object", r"wrong |instead|another |different (object|item)"),
        ("wrong_sequence", r"order|sequence|skip"),
        ("no_close", r"remains open|stayed open|not close|still open|did not grasp"),
        ("translation", ".*"),
    ],
}


def rule(name, t):
    return next(c for c, r in RULES[name] if re.search(r, t, re.IGNORECASE))


def get(name, variant):
    rows = load(name)
    field = (
        "text"
        if variant == "raw"
        else ("text_masked" if name == "records" else "masked")
    )
    for a in rows:
        a["x"] = a[field]
        a["fold"] = a["group"] if name == "vifailback" else a["task"].split("+")[0]
    if name == "records":
        rows = [r for r in rows if r["label"] in TASKS]
        if variant == "no_literal":
            rows = [
                r
                for r in rows
                if r["text"] == r["text_masked"] and r["domain"] == "realworld"
            ]
    return rows


def matrices(name, rows):
    cache = Path("cache")
    ids = (cache / (name + ".ids")).read_text().splitlines()
    lookup = {v: i for i, v in enumerate(ids)}
    sel = [lookup[digest(a["x"])] for a in rows]
    return {
        "dense": np.load(cache / (name + ".npy"))[sel],
        "uce": sparse.load_npz(cache / (name + ".binary.npz"))[sel].astype(float),
        "soft": sparse.load_npz(cache / (name + ".continuous.npz"))[sel].astype(float),
    }


def folds(rows, transfer=False):
    seq = np.arange(len(rows))
    real = [i for i, r in enumerate(rows) if r.get("domain") != "sim"]
    held = set(a["fold"] for a in rows if a.get("domain") != "sim")
    if transfer:
        yield "unseen_sim", np.array(real), np.setdiff1d(seq, real)
    else:
        for task in sorted(held):
            test = [i for i in real if rows[i]["fold"] == task]
            train = [i for i in real if rows[i]["fold"] != task]
            yield task, np.asarray(train), np.asarray(test)


def lexical(train, test):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    return v.fit_transform(train), v.transform(test)


def fit(a, b, y, C=10.0):
    if sparse.issparse(a):
        # Features never active during fitting get zero coefficients. Normalize before slicing.
        keep = a.getnnz(axis=0) > 0
        a, b = a[:, keep], b[:, keep]
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, tol=1e-7)
    clf.fit(a, y)
    return clf.predict_proba(b)


def recall(y, k):
    return np.mean(y == k)


def summary(scores, ys, which, cats):
    pred = scores.argmax(1)
    by = {}
    for group in sorted(set(which)):
        ids = np.flatnonzero(which == group)
        by[group] = {"n": len(ids), "right": int(sum(pred[ids] == ys[ids]))}
    ap = []
    hits = 0
    total = 0
    for j in range(len(cats)):
        ap.append(float(average_precision_score(ys == j, scores[:, j])))
        for group in sorted(set(which)):
            ids = np.flatnonzero(which == group)
            if len(ids) < 5:
                continue
            # Tie-neutral expected yield with five slots per task and cause.
            z = scores[ids, j]
            cut = np.sort(z)[-5]
            sure = z > cut
            tied = z == cut
            match = ys[ids] == j
            hits += sum(match[sure]) + (5 - sum(sure)) * np.mean(match[tied])
            total += 5
    return dict(
        n=len(ys),
        correct=int(sum(pred == ys)),
        accuracy=float(np.mean(pred == ys)),
        balanced=float(balanced_accuracy_score(ys, pred)),
        matrix=confusion_matrix(ys, pred, labels=range(len(cats))).tolist(),
        macro_average_precision=float(np.mean(ap)),
        per_class_ap=ap,
        precision_at_5=float(hits / total),
        review_slots=total,
        tasks=by,
    )


def evaluate(name, variant, transfer=False):
    rows = get(name, variant)
    cats = sorted(set(a["label"] for a in rows))
    text = np.array([r["x"] for r in rows])
    y = np.array([cats.index(a["label"]) for a in rows])
    X = matrices(name, rows)
    # All normalizations are per row. Each feature source has unit row norm for the shared classifier.
    norm = {k: normalize(v) for k, v in X.items()}
    n = len(rows)
    k = len(cats)
    guess = {
        m: np.zeros((n, k))
        for m in ["majority", "keywords", "tfidf", "dense", "uce", "soft", "shuffled"]
    }
    hit = np.zeros(n, int)
    groups = np.array([" " * 100] * n)
    for block, (group, tr, te) in enumerate(folds(rows, transfer)):
        assert len(set(y[tr])) == k
        assert not (set(tr) & set(te))
        # Folds group entire tasks. Captions can collapse to identical templates after masking.
        assert not (set(text[tr]) & set(text[te])), group
        hit[te] += 1
        groups[te] = group
        guess["majority"][te, np.bincount(y[tr]).argmax()] = 1
        guess["keywords"][te, [cats.index(rule(name, t)) for t in text[te]]] = 1
        a, b = lexical(text[tr], text[te])
        guess["tfidf"][te] = fit(a, b, y[tr])
        for key, M in norm.items():
            guess[key][te] = fit(M[tr], M[te], y[tr])
        guess["shuffled"][te] = fit(
            norm["uce"][tr],
            norm["uce"][te],
            np.random.default_rng(857 + block).permutation(y[tr]),
        )
    use = hit == 1
    assert not (hit > 1).any() and all(
        use == np.array([(r.get("domain") == "sim") == transfer for r in rows])
    )
    assert all(np.allclose(p[use].sum(1), 1) for p in guess.values())
    out = {
        "classes": cats,
        "n": int(use.sum()),
        "tasks": len(set(groups[use])),
        "active_mean": float(X["uce"][use].nnz / use.sum()),
        "unique_concepts": len(np.unique(X["uce"][use].indices)),
        "empty": int(sum(X["uce"][use].getnnz(axis=1) == 0)),
        "methods": {},
    }
    for name0, p in guess.items():
        out["methods"][name0] = summary(p[use], y[use], groups[use], cats)
    for name0 in ["tfidf", "dense"]:
        a = guess["uce"][use].argmax(1) == y[use]
        b = guess[name0][use].argmax(1) == y[use]
        out["uce_vs_" + name0] = {
            "only_uce": int(sum(a & ~b)),
            "only_other": int(sum(b & ~a)),
            "both": int(sum(a & b)),
            "neither": int(sum(~a & ~b)),
        }
    print(
        name,
        variant,
        transfer,
        out["n"],
        out["tasks"],
        {k: round(v["balanced"] * 100, 1) for k, v in out["methods"].items()},
        flush=True,
    )
    return out


if __name__ == "__main__":
    import sys

    folder = Path("results")
    folder.mkdir(exist_ok=True)
    for source in sys.argv[1:] or ["records", "vifailback", "guardian"]:
        cols = {}
        for variant in ["masked", "raw"] + (
            ["no_literal"] if source == "records" else []
        ):
            cols[variant] = evaluate(source, variant)
            if source == "records" and variant != "no_literal":
                cols["sim_" + variant] = evaluate(source, variant, True)
        (folder / (source + ".json")).write_text(json.dumps(cols, indent=2) + "\n")
