"""Check the saved measurements without installing LeRobot or the three CLIs."""

import json
import unittest
from pathlib import Path

RESULTS = json.loads(Path(__file__).with_name("evidence.json").read_text())


class ComparisonTest(unittest.TestCase):
    def test_numbered_commands(self):
        expected = {
            "clean": (80, 0, 39),
            "short": (79, 34, 100),
            "two": (78, 34, 101),
            "three": (77, 34, 102),
            "equal": (80, 24, 39),
            "pause": (80, 0, 39),
            "parked": (80, 0, 39),
            "spread": (80, 0, 39),
        }
        self.assertEqual(set(RESULTS), set(expected))
        for case, row in RESULTS.items():
            o = row["observed"]
            self.assertEqual(
                (o["frames"], o["wrong"], o["last_picture"]), expected[case]
            )
            if o["wrong"]:
                self.assertEqual(o["first_wrong"], 6)
                self.assertEqual(o["last_wrong"] - 5, o["wrong"])
            else:
                self.assertIsNone(o["first_wrong"])
                self.assertIsNone(o["last_wrong"])

    def test_flags_and_coverage(self):
        for case, r in RESULTS.items():
            with self.subTest(case=case):
                n = r["nightbench"]
                parked = case in ("parked", "spread")
                loss = case in ("short", "two", "three")
                repeat = case in ("equal", "pause")
                self.assertEqual(r["observed"]["constant"], parked)
                self.assertEqual(
                    r["observed"]["repeated_rgb_at"], [30] if repeat else []
                )
                self.assertEqual(n["repeats"], int(repeat))
                self.assertEqual(n["compared_pairs"], 39 if loss else 78)
                self.assertEqual(n["neighbor_risks"], int(loss))
                self.assertEqual(n["flagged_channels"], int(case == "spread"))
                self.assertEqual(n["status"]["timing"], "review" if loss else "clear")
                self.assertEqual(
                    n["status"]["repeated_frames"],
                    "uncertain" if loss else "review" if repeat else "clear",
                )
                self.assertEqual(
                    n["status"]["constant_stats"],
                    "review" if case == "spread" else "clear",
                )
                for k in ("model", "split", "camera_order"):
                    self.assertEqual(n["status"][k], "skipped")
                for k in ("duplicates", "overlap"):
                    self.assertEqual(n["status"][k], "clear")
                flags = {"Episode Health": "WARN"}
                if case == "three":
                    flags["Video Integrity"] = "WARN"
                if parked:
                    flags.update(
                        {"Anomaly Detection": "WARN", "Data Distribution": "WARN"}
                    )
                self.assertEqual(r["doctor"]["flags"], flags)
                self.assertEqual(
                    r["doctor"]["counts"],
                    {"PASS": 11 - len(flags), "WARN": len(flags), "FAIL": 0},
                )
                rules = ["INFO G001"]
                if case == "parked":
                    rules.append("WARN M005")
                if case in ("two", "three"):
                    rules.append("ERROR V002")
                self.assertCountEqual(r["lint"]["rules"], rules)
                self.assertEqual(
                    r["lint"]["counts"],
                    {
                        "ERROR": int("ERROR V002" in rules),
                        "WARN": int("WARN M005" in rules),
                        "INFO": 1,
                    },
                )

    def test_counterexamples(self):
        self.assertEqual(RESULTS["equal"]["nightbench"], RESULTS["pause"]["nightbench"])
        self.assertEqual(RESULTS["parked"]["observed"]["saved_std"], 0)
        self.assertEqual(RESULTS["spread"]["observed"]["saved_std"], 2**-19)
        self.assertEqual(RESULTS["parked"]["doctor"], RESULTS["spread"]["doctor"])


if __name__ == "__main__":
    for name, r in RESULTS.items():
        n = r["nightbench"]
        print(
            name,
            r["observed"]["wrong"],
            list(r["doctor"]["flags"]),
            r["lint"]["rules"],
            {k: v for k, v in n["status"].items() if v in ("review", "uncertain")},
        )
    unittest.main()
