"""Inspect whether one tag set represents conflicting published categories. Exploratory."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import get, matrices


def audit(rows, x):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[tuple(sorted(x[i].indices.tolist()))].append(i)
    mixed = 0
    unavoidable = 0
    conflicts = 0
    different_tasks = 0
    for indexes in groups.values():
        labels = Counter(rows[i]["label"] for i in indexes)
        if len(labels) < 2:
            continue
        mixed += 1
        conflicts += len(indexes)
        unavoidable += len(indexes) - max(labels.values())
        if len(set(rows[i]["fold"] for i in indexes)) > 1:
            different_tasks += 1
    return {
        "n": len(rows),
        "distinct_texts": len(set(r["x"] for r in rows)),
        "tag_sets": len(groups),
        "mixed_sets": mixed,
        "mixed_sets_spanning_multiple_groups": different_tasks,
        "notes_in_mixed_sets": conflicts,
        "least_mistakes_single_tagset_mapping": unavoidable,
    }


def run():
    saved = {}
    for name in ["records", "vifailback", "guardian"]:
        for domain in ["realworld", "sim"] if name == "records" else [None]:
            rows = [r for r in get(name, "masked") if r.get("domain") == domain]
            saved[domain or name] = audit(rows, matrices(name, rows)["uce"])
    Path("results/collisions.json").write_text(json.dumps(saved, indent=2) + "\n")
    print(saved)


if __name__ == "__main__":
    run()
