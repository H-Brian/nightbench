"""Offline recount. Fresh inference requires python -m direction.run."""

import json
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = json.loads((HERE / "scores.json").read_text())
RESULTS = json.loads((HERE / "results.json").read_text())
SOURCES = json.loads((HERE / "sources.json").read_text())


class TestDirection(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(len({r["video"] for r in ROWS}), 30)
        hashes = {SOURCES[f"usc_koch/video_{r['video']:06d}.mp4"]["lfs"] for r in ROWS}
        self.assertEqual(len(hashes), 30)
        self.assertEqual(
            Counter((r["direction"], r["label"]) for r in ROWS),
            {(d, k): 5 for d in (-1, 1) for k in ("failure", "suboptimal", "success")},
        )

    def test_recount(self):
        for label, methods in RESULTS.items():
            for method, report in methods.items():
                predictions = [
                    r["predictions"][method] * r["direction"]
                    for r in ROWS
                    if r["label"] == label
                ]
                self.assertEqual(
                    report,
                    dict(
                        agrees=predictions.count(1),
                        opposes=predictions.count(-1),
                        abstains=predictions.count(0),
                    ),
                )

    def test_decisions(self):
        def classify(v, t):
            return 0 if v is None or abs(v) < t else int(v > 0) - int(v < 0)

        for row in ROWS:
            f = row["features"]
            x, y = f["start"], f["end"]
            a, b = f["start_area"], f["end_area"]
            self.assertEqual(x is None, a < 0.002)
            self.assertEqual(y is None, b < 0.002)
            dx = None if x is None or y is None or max(a, b) > 4 * min(a, b) else y - x
            self.assertEqual(f["dx"], dx)
            motion, change = classify(dx, 0.12), classify(f["preference_change"], 0.002)
            self.assertEqual(
                row["predictions"],
                dict(
                    opening=0 if x is None else classify(0.5 - x, 0),
                    motion=motion,
                    tinyclip_end=classify(f["text_preference"], 0),
                    tinyclip_change=change,
                    agree_only=motion if motion == change else 0,
                ),
            )

    def test_counterexamples(self):
        successes = [r for r in ROWS if r["label"] == "success"]
        self.assertEqual(sum(r["features"]["end"] is None for r in successes), 8)
        self.assertEqual({r["predictions"]["tinyclip_end"] for r in successes}, {-1})
        self.assertEqual(
            [r["video"] for r in ROWS if r["predictions"]["agree_only"]], [6]
        )
        self.assertEqual(
            [
                (r["label"], r["direction"], r["predictions"]["agree_only"])
                for r in ROWS
                if r["video"] == 6
            ],
            [("failure", -1, -1)],
        )


if __name__ == "__main__":
    unittest.main()
