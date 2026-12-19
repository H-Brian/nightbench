"""Build README tables from the audit output, using counts rather than rounded rates."""

from pathlib import Path
import json


def build():
    res = json.loads(Path("summary.json").read_text())
    phases = ["exact", "noise", "archive"]
    labels = {
        "before": "Starting eight",
        "random": "Four more at random",
        "fixed": "Four evenly spaced",
        "gap": "Four to fill gaps",
    }
    headings = [
        "Plan",
        "New · exact position",
        "New · position error",
        "Archive · exact position",
    ]
    lines = ["| " + " | ".join(headings) + " |", "| --- | ---: | ---: | ---: |"]
    total = res["per_starter"] * res["starters"]
    for name, label in labels.items():
        row = []
        for p in phases:
            n = res[p]["hits"][name][0]
            row.append(f"{n:,} / {total:,} ({100 * n / total:.1f}%)")
        lines.append("| " + " | ".join([label] + row) + " |")
    lines.extend(
        [
            "",
            "Differences below are percentage points with 95% paired intervals. A positive number favors the gap plan.",
            "",
            "| Comparison | New · exact position | New · position error | Archive · exact position |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for p in ["before", "random", "fixed"]:
        row = []
        for phase in phases:
            stats = res[phase]["pairs"]["gap-" + p]
            delta = stats["delta"][0]
            a, b = stats["interval"][0]
            row.append(f"{delta:+.2f} ({a:+.2f} to {b:+.2f})")
        lines.append(
            "| " + " | ".join(["Fill gaps vs. " + labels[p].lower()] + row) + " |"
        )
    s = Path("README.template.md").read_text()
    assert s.count("@@TABLES@@") == 1
    Path("README.md").write_text(s.replace("@@TABLES@@", "\n".join(lines)))


if __name__ == "__main__":
    build()
