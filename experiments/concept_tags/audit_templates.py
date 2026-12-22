"""Check residual template repetition within the frozen ViFailback text subset.

Run after vifailback.py as python audit_templates.py [path/to/vifailback.jsonl].
Diagnostic only. Never used to tune retrieval; thresholds are descriptive.
"""

import json
import re
import sys
from itertools import combinations
from pathlib import Path


def grams(text):
    # Adjacent triples of normalized words. No learned weights or vocabulary.
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return set(zip(tokens, tokens[1:], tokens[2:]))


def describe(rows, field):
    x = [grams(r[field]) for r in rows]
    stats = {}
    for scope in ("all", "different_groups"):
        best = [0.0] * len(rows)
        for i, j in combinations(range(len(rows)), 2):
            if scope == "different_groups" and rows[i]["group"] == rows[j]["group"]:
                continue
            sim = len(x[i] & x[j]) / max(1, len(x[i] | x[j]))
            best[i] = max(sim, best[i])
            best[j] = max(sim, best[j])
        stats[scope] = dict(
            max_jaccard=round(max(best), 5),
            rows_ge_0_6=sum(s >= 0.60 for s in best),
            rows_ge_0_8=sum(s >= 0.80 for s in best),
        )
    return stats


def audit(rows):
    return dict(
        n=len(rows),
        opens_with_common_phrase=sum(
            r["text"].lower().startswith("the task failed because") for r in rows
        ),
        diagnostic_conclusion=sum("this indicates" in r["text"].lower() for r in rows),
        text=describe(rows, "text"),
        masked=describe(rows, "masked"),
    )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("vifailback.jsonl")
    print(
        json.dumps(
            audit([json.loads(line) for line in path.read_text().splitlines()]),
            indent=2,
        )
    )
