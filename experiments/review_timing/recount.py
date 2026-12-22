"""Recount saved decisions without network access or scientific dependencies."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

R = Path(__file__).resolve().parent / "results"


def key(row):
    return hashlib.sha256(("22-tie-" + row["key"]).encode()).hexdigest()


def groups(data):
    g = defaultdict(list)
    for r in data:
        g[r["task"]].append(r)
    return g


def labels(rows):
    return dict(
        n=len(rows),
        failed=sum(x["y"] == 0 for x in rows),
        successful=sum(x["y"] == 1 for x in rows),
    )


def measures(rows, pred):
    good = sum(r["y"] == 1 for r in rows)
    bad = len(rows) - good
    tp = sum(r["y"] == 0 and pred(r) < 0 for r in rows)
    fp = sum(r["y"] == 1 and pred(r) < 0 for r in rows)
    cleared = sum(r["y"] == 0 and pred(r) > 0 for r in rows)
    correct = sum(r["y"] == 1 and pred(r) > 0 for r in rows)
    unresolved = len(rows) - tp - fp - cleared - correct
    return dict(
        flagged=tp + fp,
        failures_found=tp,
        false_alarms=fp,
        unflagged_failures=bad - tp,
        called_success_on_failure=cleared,
        called_success_on_success=correct,
        abstain=unresolved,
        correct=tp + correct,
        balanced_accuracy=round((tp / bad + correct / good) / 2, 4)
        if good and bad
        else None,
    )


def ranked(rows, method):
    return sorted(rows, key=lambda r: (r["scores"][method], key(r)))


def order(rows, methods):
    if len(methods) == 1:
        return ranked(rows, methods[0])
    totals = defaultdict(float)
    for m in methods:
        # Midranks for tied values, stable ID only for ties at final selection.
        ordered = ranked(rows, m)
        for i, r in enumerate(ordered):
            v = r["scores"][m]
            totals[r["key"]] += sum(
                (s["scores"][m] < v) + 0.5 * (s["scores"][m] == v) for s in rows
            )
    return sorted(rows, key=lambda r: (totals[r["key"]], key(r)))


def selected(rows):
    return dict(
        reviews=len(rows),
        failures_found=sum(r["y"] == 0 for r in rows),
        false_alarms=sum(r["y"] == 1 for r in rows),
    )


def consensus(row, methods):
    a = [row["scores"][m] for m in methods]
    return -1 if max(a) < 0 else 1 if min(a) > 0 else 0


def compare(rows):
    methods = list(rows[0]["scores"])
    out = labels(rows)
    out["by_method"] = {m: measures(rows, lambda r: r["scores"][m]) for m in methods}
    pairs = [["rgb", "dinov2"]] + ([["color", "dinov2"]] if "color" in methods else [])
    out["consensus"] = {}
    for pair in pairs:
        name = "+".join(pair)
        alerts = measures(rows, lambda r: consensus(r, pair))
        matching = {m: [] for m in pair}
        for task, rr in groups(rows).items():
            n = sum(consensus(r, pair) < 0 for r in rr)
            for m in pair:
                matching[m].extend(ranked(rr, m)[:n])
        out["consensus"][name] = {
            "agree": alerts,
            "matched_review": {m: selected(items) for m, items in matching.items()},
        }
    out["budget"] = {}
    for mm in [[m] for m in methods] + pairs:
        top = [
            x
            for rr in groups(rows).values()
            for x in order(rr, mm)[: math.ceil(len(rr) / 5)]
        ]
        out["budget"]["+".join(mm)] = selected(top)
    out["budget"]["longest_first"] = selected(
        [
            x
            for rr in groups(rows).values()
            for x in sorted(rr, key=lambda a: (-a["n"], key(a)))[
                : math.ceil(len(rr) / 5)
            ]
        ]
    )
    out["budget"]["random_expected_failures"] = round(
        sum(
            math.ceil(len(g) / 5) * labels(g)["failed"] / len(g)
            for g in groups(rows).values()
        ),
        3,
    )
    return out


def matched_length(rows):
    options = sorted(
        (abs(x["n"] - y["n"]) / max(x["n"], y["n"]), key(x), key(y), x["idx"], y["idx"])
        for x in rows
        if x["y"] == 0
        for y in rows
        if y["y"] == 1 and x["task"] == y["task"] and x["policy"] == y["policy"]
    )
    index = {x["idx"]: x for x in rows}
    used = set()
    pairs = []
    for gap, _, __, a, b in options:
        if gap > 0.05:
            break
        if a in used or b in used:
            continue
        used.update([a, b])
        pairs.append([a, b])
    result = {"pairs": pairs, "n_pairs": len(pairs)}
    if pairs:
        result.update(compare([index[i] for p in pairs for i in p]))
        result["positive_ranked_higher"] = {
            m: sum(
                (index[a]["scores"][m] < index[b]["scores"][m])
                + 0.5 * (index[a]["scores"][m] == index[b]["scores"][m])
                for a, b in pairs
            )
            for m in rows[0]["scores"]
        }
    return result


def read(name):
    return json.loads((R / (name + ".json")).read_text())["episodes"]


def summary():
    out = {}
    for name in (
        "bowls",
        "bowls_earlier",
        "bowls_no_corrections",
        "bowls_no_demo",
        "pens",
        "pens_reverse",
        "arm",
    ):
        rows = read(name)
        stats = compare(rows)
        if name == "bowls":
            wrong = [x for x in rows if x["failure"] == "wrong_object"]
            stats["reversals"] = {
                m: sorted(x["idx"] for x in wrong if x["scores"][m] < 0)
                for m in rows[0]["scores"]
            }
            stats["wrong_object_ids"] = sorted(x["idx"] for x in wrong)
        if name == "arm":
            bytask = {k: compare(v) for k, v in groups(rows).items()}
            stats["by_task"] = bytask
            stats["matched_length"] = matched_length(rows)
            stats["task_macro_ba"] = {
                m: round(
                    mean(
                        t["by_method"][m]["balanced_accuracy"]
                        for t in bytask.values()
                        if t["by_method"][m]["balanced_accuracy"] is not None
                    ),
                    4,
                )
                for m in rows[0]["scores"]
            }
            saved = read("arm_saved")
            subset = {r["key"] for r in rows}
            out["recount_only"] = {}
            for key_name, rr in [
                ("all", saved),
                ("eligible", [x for x in saved if x["key"] in subset]),
            ]:
                out["recount_only"][key_name] = labels(rr)
                for m in ["RoboJev-27B", "open/robometer-4b"]:
                    present = [x for x in rr if m in x["scores"]]
                    out["recount_only"][key_name][m] = dict(
                        n=len(present), **measures(present, lambda x: x["scores"][m])
                    )
        out[name] = stats
    return out


def display(o):
    for k, s in o.items():
        if k == "recount_only":
            continue
        print(
            k,
            "N,failures",
            s["n"],
            s["failed"],
            "   method=failures detected/false alarms at zero, then failures in budget",
        )
        print(
            "  ",
            " ".join(
                f"{m}={w['failures_found']}/{w['false_alarms']},{s['budget'][m]['failures_found']}"
                for m, w in s["by_method"].items()
                if not m.endswith("_start")
            ),
        )
        for m, c in s["consensus"].items():
            print(
                "  ",
                m,
                c["agree"],
                "matched-review false alarms",
                [v["false_alarms"] for v in c["matched_review"].values()],
                "budget",
                s["budget"][m],
            )


if __name__ == "__main__":
    result = summary()
    display(result)
    (R / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
