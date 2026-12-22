"""Recount the saved scores with the standard library. No inference here."""

import json
import math
from collections import Counter
from pathlib import Path


def recount(data, views=("end", "start")):
    assert (
        data["reference_n"] == data["test_n"] == 44
        and data["reference_successes"] == 23
        and data["test_successes"] == 21
    )
    identities = None
    for view in views:
        z = data["views"][view]
        rows = z["held_out"]
        assert len(rows) == 44 and sum(r["success"] for r in rows) == 21
        labels = {r["episode"]: r["success"] for r in rows}
        assert len(labels) == 44 and min(labels) == 57 and max(labels) <= 100
        assert set(labels.values()) == {0, 1}
        if identities is not None:
            assert labels == identities
        identities = labels
        groups = {}
        for row in rows:
            code = tuple(row["active_ids"])
            assert code == tuple(sorted(set(code))) and all(
                0 <= k < 62311 for k in code
            )
            counts = groups.setdefault(code, [0, 0])
            counts[row["success"]] += 1
        mixed = [group for group in groups.values() if min(group) > 0]
        collisions = {
            "unique_binary_vectors": len(groups),
            "vectors_with_both_outcomes": len(mixed),
            "episodes_with_both_outcomes": sum(map(sum, mixed)),
            "minimum_misses_using_binary_only": sum(map(min, mixed)),
        }
        assert collisions == z["held_out_binary_collisions"]
        for ids, totals in z["exploratory_tag_counts"].items():
            active_ids = set(map(int, ids.split("_")))
            for success, key in [(0, "failure_23"), (1, "success_21")]:
                assert totals[key] == sum(
                    1
                    for row in rows
                    if row["success"] == success
                    and active_ids.intersection(row["active_ids"])
                )
        for key in ["rgb24", "dense", "uce_binary", "uce_continuous"]:
            counts = Counter()
            scores = {0: [], 1: []}
            for row in rows:
                score = row["scores"][key]
                assert math.isfinite(score)
                label = row["success"]
                scores[label].append(score)
                if score == 0:
                    counts["tied"] += 1
                elif bool(label) == (score > 0):
                    counts["correct"] += 1
                elif score > 0:
                    counts["false_success"] += 1
                else:
                    counts["false_failure"] += 1
            counts["pairwise_auc"] = round(
                sum(
                    1 if a > b else 0.5 if a == b else 0
                    for a in scores[1]
                    for b in scores[0]
                )
                / (21 * 23),
                6,
            )
            assert counts == Counter(z["performance"][key]), (view, key, counts)
        print(view, {k: v["correct"] for k, v in z["performance"].items()})
    return True


def sensitivity_recount(data, high):
    """Reconcile the original mixed groups with the new 280-token codes."""
    rows = data["views"]["end"]["held_out"]
    outcomes = {}
    for row in rows:
        outcomes.setdefault(tuple(row["active_ids"]), set()).add(row["success"])
    selected = {
        str(row["episode"]): row["success"]
        for row in rows
        if len(outcomes[tuple(row["active_ids"])]) == 2
    }
    assert set(selected) == set(high["active_ids_280_by_episode"])
    grouped = {}
    for i, ids in high["active_ids_280_by_episode"].items():
        assert sorted(set(ids)) == ids and all(0 <= k < 62311 for k in ids)
        grouped.setdefault(tuple(ids), []).append(selected[i])
    mixed = [items for items in grouped.values() if len(set(items)) > 1]
    stats = {
        "unique_binary_vectors": len(grouped),
        "vectors_with_both_outcomes": len(mixed),
        "episodes_with_both_outcomes": sum(map(len, mixed)),
        "minimum_misses_using_binary_only": sum(
            min(items.count(0), items.count(1)) for items in mixed
        ),
    }
    assert stats == high["held_out_binary_collisions"]
    print("280-token recheck", stats)
    return True


if __name__ == "__main__":
    data = json.loads(Path("image_results.json").read_text())
    recount(data)
    sensitivity_recount(data, json.loads(Path("sensitivity.json").read_text()))
