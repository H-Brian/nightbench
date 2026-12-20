"""Recount evidence and reject shifted windows or changed controls."""

import unittest
from pathlib import Path

from lag_summary import check_lag
from recount import read

FILES = Path(__file__).with_name("evidence")


class LagTest(unittest.TestCase):
    def setUp(self):
        self.rows = read(FILES / "lag.jsonl")
        self.saved = read(FILES / "recorded.jsonl")

    def test_recount(self):
        result = check_lag(self.rows, self.saved)
        self.assertEqual(result["windows"], 10)
        arm = result["arm"]
        self.assertAlmostEqual(arm["mean_reference_error"], 0.097071, places=5)

        self.assertAlmostEqual(arm["mean_advanced_error"], 0.094200, places=5)
        self.assertAlmostEqual(arm["mean_shift"], 0.013804, places=5)
        self.assertAlmostEqual(arm["mean_redraw_shift"], 0.050771, places=5)
        self.assertEqual((arm["higher_error"], arm["lower_error"]), (5, 5))
        gripper = result["gripper"]
        self.assertEqual((gripper["higher_error"], gripper["lower_error"]), (3, 7))
        for k in ("arm", "gripper"):
            self.assertEqual(result[k]["changed_windows"], 10)
            self.assertTrue(
                all(
                    row["shift"][k] < old["tests"]["redraw"][k]
                    for row, old in zip(self.rows, self.saved, strict=True)
                )
            )

    def test_average_reversal(self):
        errors = [r["advanced"]["arm"] - r["reference"]["arm"] for r in self.rows]
        largest = max(range(len(errors)), key=lambda i: abs(errors[i]))
        row = self.rows[largest]
        self.assertEqual((row["episode"], row["frame"]), (37, 216))
        self.assertLess(sum(errors), 0)
        self.assertGreater(sum(errors) - errors[largest], 0)

    def test_wrong_offset(self):
        self.rows[0]["top_frame"] -= 2
        self.assertRaises(AssertionError, check_lag, self.rows, self.saved)

    def test_wrong_seed(self):
        self.rows[0]["seed"] += 1
        self.assertRaises(AssertionError, check_lag, self.rows, self.saved)

    def test_changed_control(self):
        self.rows[0]["reference"]["arm"] += 1e-10
        self.assertRaises(AssertionError, check_lag, self.rows, self.saved)

    def test_missing_window(self):
        self.assertRaises(AssertionError, check_lag, self.rows[:-1], self.saved)

    def test_impossible_shift(self):
        self.rows[0]["shift"]["arm"] = 10**6
        self.assertRaises(AssertionError, check_lag, self.rows, self.saved)

    def test_missing_gripper_error(self):
        self.rows[-1]["advanced"]["gripper"] = float("nan")
        self.assertRaises(AssertionError, check_lag, self.rows, self.saved)
