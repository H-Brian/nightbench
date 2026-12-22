"""Run the prototype blind to evaluation labels, then check against references. No weights needed."""

import json
import math
from pathlib import Path

from evaluate import folds, get
from triage import rank


def run(name, transfer=False):
    rows = get(name, "masked")
    truth = {str(i): r["label"] for i, r in enumerate(rows)}
    sums = {
        "total": 0,
        "errors": 0,
        "inspect": 0,
        "caught": 0,
        "unseen_vocabulary": 0,
        "random_expected": 0.0,
    }
    by = {}
    for group, tr, te in folds(rows, transfer):
        ref = [dict(text=rows[i]["x"], label=rows[i]["label"]) for i in tr]
        incoming = [dict(id=str(i), text=rows[i]["x"]) for i in te]
        # No test labels are supplied to rank(). Use the first tenth within each batch.
        q = rank(ref, incoming)
        miss = [r["suggested"] != truth[r["id"]] for r in q]
        size = math.ceil(len(te) / 10)
        d = {
            "total": len(te),
            "errors": sum(miss),
            "inspect": size,
            "caught": sum(miss[:size]),
            "unseen_vocabulary": sum(r["no_shared_words"] for r in q),
            "random_expected": size * sum(miss) / len(te),
        }
        by[group] = d
        for k, v in d.items():
            sums[k] += v
    return {"summary": sums, "by_group": by}


if __name__ == "__main__":
    out = Path("results")
    out.mkdir(exist_ok=True)
    full = {
        "real": run("records"),
        "sim": run("records", True),
        "second": run("vifailback"),
    }
    for k, v in full.items():
        print(k, v["summary"])
    (out / "queue.json").write_text(json.dumps(full, indent=2) + "\n")
