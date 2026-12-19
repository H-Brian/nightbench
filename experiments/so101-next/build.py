"""Build the standalone local planner and interactive report from the verified tables."""

from pathlib import Path
from recommend import plan
import json


def build(summary, output):
    opening = "Across 24 simulated starting sets, filling gaps produced 75 more lifts than four random additions. A simple evenly spaced plan came within two lifts of the gap plan."
    interpretation = "For this arm and task, cover the working range when time is limited. Of the 75 extra lifts over random placement, 61 came from the farthest quarter of test positions. This test found little added benefit from personalizing the four distances. Results are specific to a known-position pickup task and a simple movement model."
    assert {k: v[0] for k, v in summary["exact"]["hits"].items()} == dict(
        before=1727, gap=1888, fixed=1886, random=1813
    )
    caps = json.loads(Path("choices.json").read_text())
    summary["examples"] = {}
    summary["additions"] = {}
    import csv

    with Path("collection.csv").open(newline="") as f:
        fail = {
            int(row["scene_or_episode"])
            for row in csv.DictReader(f)
            if row["source"] == "new" and row["teacher_hit"] == "0"
        }
    assert len(fail) == 9
    for name, blocks in caps.items():
        summary["additions"][name] = [
            {
                m: [[round(t["cm"][str(k)], 4), k in fail] for k in t[m][8:]]
                for m in ["gap", "random", "fixed"]
            }
            for t in blocks
        ]

    for method, plans in caps.items():
        summary["examples"][method] = []
        for task in plans:
            vals = [round(task["cm"][str(x)], 3) for x in task["before"]]
            assert [r["target_cm"] for r in plan(vals)] == task["targets"]["gap"]
            summary["examples"][method].append(vals)
    assert sum(len(set(t["gap"][8:]) & set(t["fixed"][8:])) for t in caps["new"]) == 37
    assert summary["training"] == dict(
        demos=440, failed=9, failed_by_method=dict(before=0, gap=5, fixed=8, random=1)
    )
    for m, n in [("fixed", 9), ("gap", 28), ("random", 42)]:
        assert len({i for t in caps["archive"] for i in t[m][8:]}) == n
    if "archive" in summary:
        assert {k: v[0] for k, v in summary["archive"]["hits"].items()} == dict(
            before=1459, gap=1702, fixed=1788, random=1630
        )
    summary["teaser"] = opening
    summary["interpret"] = interpretation
    summary["sensitive"] = (
        "The archive check favored even spacing by 86 lifts over filling gaps. The even plan repeatedly selected the same recordings. Just nine distinct recordings filled its 96 slots across the 24 sets, so their specific quality could matter as much as their placement."
    )
    data = json.dumps(summary, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = Path("planner.html").read_text()
    assert page.count("__STUDY__") == 1
    Path(output).write_text(page.replace("__STUDY__", data))


if __name__ == "__main__":
    s = json.loads(Path("summary.json").read_text())
    for phase in ("exact", "archive", "noise"):
        assert len(s[phase]["blocks"]["gap"]) == 24
    build(s, "Nightbench-Next.html")
