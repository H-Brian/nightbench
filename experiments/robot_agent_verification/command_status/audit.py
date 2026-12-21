"""Audit released EmbodiedBench manipulation traces, without images or a model."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "EmbodiedBench/EB-Man_trajectory_dataset"
REVISION = "0d0ecef2891dc06dc4422734cd98e40057438ac7"
FILENAME = "eb-man_dataset_multi_step.json"
SHA256 = "7af29d9e82fda46cf125bdae3a689a88de30ed5fb909823905786a78f48389cb"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILENAME}"
FEEDBACK = {0: "Last action was unsuccessful.", 1: "Last action was successful."}


def binary(value):
    # JSON numbers only; no truthiness coercion of unknowns or strings.
    if type(value) in (int, float) and value in (0, 1):
        return int(value)
    return None


def inspect_episode(episode):
    key = (episode["model_name"], episode["eval_set"], episode["episode_id"])
    goal = binary(episode.get("success"))
    plans = episode.get("trajectory")
    if not isinstance(plans, list):
        raise ValueError(f"Missing trajectory: {key}")
    actions = []
    for plan in plans:
        if not isinstance(plan.get("executable_plan"), list):
            raise ValueError(f"Missing plan: {key}")
        actions.extend(plan["executable_plan"])
    ids = [a.get("step_id") for a in actions]
    statuses = [binary(a.get("action_success")) for a in actions]
    unknown = sum(s is None for s in statuses)
    complete = ids == list(range(1, len(ids) + 1)) and unknown == 0
    inconsistent = sum(
        s is not None and a.get("env_feedback") != FEEDBACK[s]
        for a, s in zip(actions, statuses)
    )
    # A status heuristic is not an independent outcome. Missing information
    # stays unknown; do not assume failure, success, or safe motion.
    available = bool(actions) and complete
    predictions = {
        "all_positive": int(all(statuses)) if available else None,
        "last_positive": statuses[-1] if available else None,
        "any_positive": int(any(statuses)) if available else None,
    }
    return dict(key=key, goal=goal, count=len(actions), unknown=unknown,
                complete=complete, inconsistent=inconsistent, statuses=statuses,
                predictions=predictions)


def group_metrics(rows):
    out = Counter()
    for row in rows:
        out["episodes"] += 1
        out["goal_positive"] += row["goal"] == 1
        out["goal_negative"] += row["goal"] == 0
        out["goal_unknown"] += row["goal"] is None
        out["commands"] += row["count"]
        out["positive_commands"] += row["statuses"].count(1)
        out["negative_commands"] += row["statuses"].count(0)
        out["unknown_commands"] += row["unknown"]
        out["feedback_mismatches"] += row["inconsistent"]
        out["empty_episodes"] += not row["count"]
        out["noncontiguous_or_unknown"] += not row["complete"]
        out["goal_success_with_command_failure"] += (
            row["goal"] == 1 and 0 in row["statuses"]
        )
    for key in ("episodes", "goal_positive", "goal_negative", "goal_unknown",
                "commands", "positive_commands", "negative_commands", "unknown_commands",
                "feedback_mismatches", "empty_episodes", "noncontiguous_or_unknown",
                "goal_success_with_command_failure"):
        out[key] += 0
    return dict(out)


def compare(rows, field):
    counts = Counter()
    for row in rows:
        y, p = row["goal"], row["predictions"][field]
        if y is None or p is None:
            counts["unknown"] += 1
        else:
            counts[{(1,1):"tp", (0,1):"fp", (0,0):"tn", (1,0):"fn"}[y,p]] += 1
    result = {k: counts[k] for k in ["tp","fp","tn","fn","unknown"]}
    result["precision_when_positive"] = (
        counts["tp"] / (counts["tp"] + counts["fp"])
        if counts["tp"] + counts["fp"] else None
    )
    return result


def audit(episodes):
    rows = [inspect_episode(row) for row in episodes]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate episode identity")
    model_groups, subset_groups = defaultdict(list), defaultdict(list)
    for r in rows:
        model_groups[r["key"][0]].append(r)
        subset_groups[r["key"][1]].append(r)
    def summarize(rs):
        return {"counts": group_metrics(rs),
                "baselines": {k: compare(rs, k) for k in
                              ("all_positive", "last_positive", "any_positive")}}
    return {
        "dataset": DATASET, "revision": REVISION, "sha256": SHA256,
        "overall": summarize(rows),
        "by_model": {k: summarize(v) for k,v in sorted(model_groups.items())},
        "by_subset": {k: summarize(v) for k,v in sorted(subset_groups.items())},
        "examples": {
            "all_positive_task_failed": [list(r["key"]) for r in rows
                 if r["goal"] == 0 and r["predictions"]["all_positive"] == 1][:5],
            "task_succeeded_after_failed_command": [list(r["key"]) for r in rows
                 if r["goal"] == 1 and 0 in r["statuses"]],
            "empty": [list(r["key"]) for r in rows if not r["count"]],
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-unpinned", action="store_true",
                   help="Analyze alternative JSON for development (not a reproduction)")
    args = p.parse_args()
    raw = args.input.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != SHA256 and not args.allow_unpinned:
        p.error(f"SHA256 mismatch: {actual}")
    result = audit(json.loads(raw))
    result["sha256"] = actual
    result["pinned_input_verified"] = actual == SHA256
    if actual != SHA256:
        result["dataset"] = result["revision"] = None
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
