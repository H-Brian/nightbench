"""Recount the paired comparison with the Python standard library alone.

Run inside studies/xarm-video. Pass --write to regenerate the derived CSV and chart.
An omitted fold is removed from scoring only. None of these exercises retrain a model.
"""

import argparse
import csv
import json
from pathlib import Path

RUN = Path("run")
MODELS = ("logreg", "avgpool", "latepool")


def read_scores(model):
    scores = {}
    with (RUN / f"{model}-paired.csv").open() as stream:
        for row in csv.DictReader(stream):
            seed, clip, fold, label = (
                int(row[k]) for k in ("seed", "clip", "fold", "label")
            )
            assert seed in range(3) and fold in range(10) and label in (0, 1)
            assert (seed, clip) not in scores
            probs = [float(row["prob_" + k]) for k in ("seen", "unseen")]
            assert all(0 <= p <= 1 for p in probs)
            scores[seed, clip] = (fold, label, *[(p >= 0.5) == label for p in probs])
    return scores


def compare():
    scores = {m: read_scores(m) for m in MODELS}
    with (RUN / "labels.csv").open() as f:
        labels = [int(r["labels"]) for r in csv.DictReader(f)]
    parts = {p["name"]: p for p in json.loads((RUN / "partitions.json").read_text())}
    expected = {
        (seed, clip): (f, labels[clip])
        for f in range(10)
        for clip in parts[f"a{f}"]["test"]
        for seed in range(3)
    }
    assert len(expected) == 2394
    for score in scores.values():
        assert {k: v[:2] for k, v in score.items()} == expected

    def summarize(tag, keys):
        row = {"scope": tag, "decisions": len(keys)}
        for i, condition in enumerate(("seen", "unseen"), start=2):
            counts = [sum(scores[m][k][i] for k in keys) for m in MODELS]
            row.update({f"{m}_{condition}_correct": v for m, v in zip(MODELS, counts)})
            row[condition + "_logreg_minus_avgpool_pp"] = (
                100 * (counts[0] - counts[1]) / len(keys)
            )
        return row

    rows = [summarize("all", list(expected))]
    for seed in range(3):
        rows.append(summarize(f"seed_{seed}", [k for k in expected if k[0] == seed]))
    for f in range(10):
        rows.append(
            summarize(f"omit_{f}", [k for k, v in expected.items() if v[0] != f])
        )
    return rows


def chart(row):
    n = row["decisions"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 484" width="960" height="484" role="img">',
        "<title>Accuracy of two video classifiers on the same xArm attempts</title>",
        "<desc>The final-frame model leads on familiar examples. The eight-frame model leads on unseen examples.</desc>",
        '<rect width="960" height="484" rx="16" fill="#f3f7f8"/>',
        '<g font-family="Arial, Liberation Sans, sans-serif" fill="#112e3d">',
    ]
    parts += [
        '<text x="38" y="52" font-weight="700" font-size="31">Which model judged more attempts correctly?</text>',
        '<text x="39" y="87" fill="#415e70" font-size="22">Accuracy on the same 798 xArm videos across three model initializations</text>',
        '<path d="M38 111H922" stroke="#b9ced5"/>',
    ]
    for x, t in ((285, "Copy in training"), (675, "No copy in training")):
        parts.append(
            f'<text x="{x}" y="153" text-anchor="middle" font-weight="700" font-size="24">{t}</text>'
        )
        parts.append(f'<path d="M{x} 178V449" stroke="#bdd1d8" stroke-width="2"/>')
    for m, label, color in (
        ("logreg", "Final frame", "#006c61"),
        ("avgpool", "Eight frames", "#3b50a1"),
    ):
        left, right = [
            100 * row[m + "_" + c + "_correct"] / n for c in ("seen", "unseen")
        ]
        points = [(285, left), (675, right)]
        y1, y2 = [round(425 - (v - 83) * 72) for x, v in points]
        parts.append(
            f'<path d="M285 {y1}L675 {y2}" stroke="{color}" stroke-width="6" fill="none"/>'
        )
        for (x, value), y in zip(points, (y1, y2)):
            a, dx = ("end", -24) if x == 285 else ("start", 24)
            if m == "logreg":
                parts.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{color}"/>')
            else:
                parts.append(
                    f'<rect x="{x - 9}" y="{y - 9}" width="18" height="18" fill="{color}"/>'
                )
            parts.append(
                f'<text x="{x + dx}" y="{y + 9}" text-anchor="{a}" fill="{color}" font-size="28" font-weight="700">{value:.2f}%</text>'
            )
            parts.append(
                f'<text x="{x + dx * 5.875}" y="{y + 7}" text-anchor="{a}" fill="{color}" font-size="20">{label}</text>'
            )
    return "\n".join(parts + ["</g>", "</svg>", ""])


def reversal(row):
    return (
        row["seen_logreg_minus_avgpool_pp"] > 0 > row["unseen_logreg_minus_avgpool_pp"]
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions to verify results.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="rebuild comparison.csv and ranking.svg"
    )
    args = parser.parse_args()
    rows = compare()
    total = rows[0]
    n = total["decisions"]
    print(f"{n} matched decisions per condition")
    for m in MODELS:
        a, b = [total[m + "_" + key + "_correct"] for key in ("seen", "unseen")]
        print(
            f"{m:10s}   familiar {a} ({a / n:.2%})   new {b} ({b / n:.2%})   change {100 * (a - b) / n:+.2f} points"
        )
    for k in ("seen", "unseen"):
        delta = total["logreg_" + k + "_correct"] - total["avgpool_" + k + "_correct"]
        print(
            f"Final frame minus eight frames ({k}): {delta:+d} correct, {100 * delta / n:+.2f} points"
        )
    print(
        "Final frame leads only on familiar inputs in",
        sum(map(reversal, rows[1:4])),
        "of 3 seeds and",
        sum(map(reversal, rows[4:])),
        "of 10 leave-one-group-out summaries.",
    )
    if args.write:
        with (RUN / "comparison.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=total.keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        Path("ranking.svg").write_text(chart(total))
