import csv
import json
import unittest
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("routing_recount", ROOT / "recount.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class RoutingTests(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(audit.choose([1, 2], [3, 4]), "keep")
        self.assertEqual(audit.choose([9, 5], [3, 4]), "reverse")
        self.assertEqual(audit.choose([1, 3], [2, 4]), "abstain")
        self.assertEqual(audit.choose([0], [audit.GUARD]), "abstain")
        with self.assertRaises(ValueError):
            audit.choose([float("nan")], [1])

    def test_replay(self):
        r = audit.recount()["replay"]
        for h, ratio in [(1, 3.29445766), (50, 8.24698877)]:
            self.assertEqual(r[f"act_{h}"]["abstain"], 20)
            v = r[f"smolvla_{h}"]
            self.assertEqual((v["correct"], v["reversals_found"]), (20, 10))
            self.assertAlmostEqual(v["median_ratio"], ratio)

    def test_missing_and_duplicate(self):
        with (ROOT / "eraser.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        for invalid in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                audit.replay(invalid)

    def test_simulation(self):
        s = audit.recount()["simulation"]
        self.assertEqual(s["closer_50"]["original"], 5)
        self.assertEqual((s["grasped"]["original"], s["grasped"]["swapped"]), (5, 1))
        self.assertEqual(s["success"], dict(original=1, swapped=1, both=0, neither=3))
        self.assertEqual((s["held_200ms"]["original"], s["held_200ms"]["swapped"]), (1, 0))
        pairs = json.loads((ROOT / "cube.json").read_text())
        pairs[0]["swap"]["longest_hold_steps"] = 10
        with self.assertRaises(ValueError):
            audit.simulation(pairs)


if __name__ == "__main__":
    unittest.main()
