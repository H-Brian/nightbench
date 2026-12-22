"""Check the saved window comparison, including an artificial counterexample."""
import unittest
from window_check import counts, load, margins


class Window(unittest.TestCase):
    def test_paired_decisions(self):
        rows = load()
        self.assertEqual(len({r["idx"] for r in rows}), 67)
        self.assertEqual(sum(r["marked"] for r in rows), 11)
        self.assertTrue(all(r["y"] for r in rows if r["marked"]))
        self.assertTrue(all(max(r["grid"]) < 0 for r in rows if not r["y"]))
        out = counts(rows)
        self.assertEqual(out["two"], out["any"])
        self.assertEqual(out["any"], out["three"])
        self.assertEqual(out["two"]["alarms"], [7, 23, 57])
        self.assertEqual(len(out["last"]["alarms"]), 10)
        marked = {r["idx"] for r in rows if r["marked"]}
        self.assertTrue(set(out["last"]["alarms"]) <= marked)
        for m in out.values():
            self.assertEqual(len(m["failures"]), 23)
            self.assertFalse(m["unknown"])

    def test_counterexamples(self):
        # Both a reset and a dropped object can start positive and end negative.
        scores = margins([1]*5 + [-1]*16)
        self.assertLess(scores["last"], 0)
        self.assertTrue(all(scores[x] > 0 for x in ("two", "any", "three")))
        brief = margins([-1]*10 + [1] + [-1]*10)
        self.assertGreater(brief["any"], 0)
        self.assertLess(brief["three"], 0)
        self.assertLess(brief["two"], 0)
        with self.assertRaises(ValueError):
            margins([1])


if __name__ == "__main__":
    unittest.main()
