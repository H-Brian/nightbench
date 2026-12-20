"""Check saved results using only Python's standard library."""

import hashlib
import unittest
from pathlib import Path

import importlib.util

spec = importlib.util.spec_from_file_location("timing_recount", Path(__file__).with_name("recount.py"))
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)
ONSETS, read, validate = timing.ONSETS, timing.read, timing.validate


class TestVisualTiming(unittest.TestCase):
    def setUp(self):
        self.rows = read()

    def test_scene(self):
        xml = Path(__file__).with_name("bench.xml").read_bytes().replace(b"\r\n", b"\n")
        digest = "4f6dccb513cf03099c2ae999a2d176dff14dffa9986b3bf62305ea9b0e44e6dc"
        self.assertEqual(hashlib.sha256(xml).hexdigest(), digest)

    def test_paired_outcomes(self):
        scores = validate(self.rows)
        self.assertEqual(len(scores), 736)
        for i in range(16):
            for onset in ONSETS:
                reference = scores[onset, i, "seven"]
                self.assertEqual(reference, onset < 590)
                self.assertEqual(scores[onset, i, "last_only"], reference)
                self.assertEqual(scores[onset, i, "late"], reference)
                if onset < 590:
                    self.assertEqual(scores[onset, i, "once"], onset == -1)
                    self.assertEqual(scores[onset, i, "early"], onset in (-1, 120))
                    self.assertEqual(scores[onset, i, "middle"], onset in (-1, 120, 300))
                    self.assertTrue(scores[onset, i, "three"])
                    self.assertTrue(scores[onset, i, "four"])

    def test_missing_or_duplicate(self):
        with self.assertRaises(ValueError):
            validate(self.rows[:-1])
        with self.assertRaises(ValueError):
            validate(self.rows[:-1] + [self.rows[0]])

    def test_bad_evidence(self):
        for change in [
            {"start": "0" * 16}, {"min_lift_mm": "nan"}, {"success": "0"},
            {"contact_ticks": "124"}, {"min_lift_mm": "49.99"}, {"min_force_N": "0"},
        ]:
            rows = [r.copy() for r in self.rows]
            next(r for r in rows if r["success"] == "1").update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(rows)


if __name__ == "__main__":
    unittest.main()
