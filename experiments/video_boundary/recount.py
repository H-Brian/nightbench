"""Score three retention rules on the same measured batches. No model predictions."""

import json
from pathlib import Path


def score(r, backend, rule):
    s = dict(correct=0, wrong=0, foreign=0, errors=0, withheld=0)
    for ep, labels in enumerate(r[backend]):
        a, b = r["spans"][ep]
        for i, x in enumerate(labels):
            if (rule == "tail_only" and a + i >= b) or (
                rule == "hold_episode" and b - a < len(labels)
            ):
                s["withheld"] += 1
            elif isinstance(x, str):
                s["errors"] += 1
            elif x == r["action_ids"][ep * 40 + i]:
                s["correct"] += 1
            else:
                s["wrong"] += 1
                s["foreign"] += int(x // 100 != ep)
    return s


def summarize(data):
    results = {}
    for key, r in data.items():
        for rule in ("original", "tail_only", "hold_episode"):
            a = score(r, "pyav", rule)
            if a != score(r, "torchcodec", rule):
                raise ValueError("different decoder outcomes")
            results.setdefault(key, {})[rule] = a
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(json.loads(Path(__file__).with_name("audit.json").read_text())),
            indent=2,
        )
    )
