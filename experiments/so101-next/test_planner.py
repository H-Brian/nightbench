"""Run with python -m unittest test_planner. No dataset or simulator needed."""

from recommend import plan
import unittest, json, subprocess, sys, csv, io
from pathlib import Path
from dataset_distances import index_pair


class PlannerTests(unittest.TestCase):
    def test_largest_gap(self):
        self.assertEqual(self.positions([16, 20, 28, 36], 16, 36, 2), [24, 32])

    def positions(self, *args):
        return [r["target_cm"] for r in plan(*args)]

    def test_both_limits(self):
        self.assertEqual(self.positions([22, 23, 24], 16, 39.5, 2), [39.5, 31.7])

    def test_duplicates(self):
        self.assertEqual(plan([22, 23, 24]), plan([23, 22, 23, 24]))

    def test_endpoints(self):
        self.assertEqual(
            self.positions([], 16, 39.5, 4, "fixed"), [16, 23.8, 31.7, 39.5]
        )

    def test_one(self):
        self.assertEqual(self.positions([], 16, 39.5, 1), [27.8])
        self.assertEqual(self.positions([22], 16, 39.5, 1, "fixed"), [27.8])

    def test_saturation(self):
        self.assertEqual(self.positions([16, 16.1], 16, 16.1, 2), [])

    def test_invalid(self):
        for args in [
            ([float("nan")],),
            ([float("inf")],),
            ([-2],),
            ([], 8, 1),
            ([], 1, 2, 0),
            ([], 1, 2, 12),
            ([], 1, 2, 1, "x"),
            ([], 0, 10),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args)

    def test_range(self):
        for method in ["fixed", "gap"]:
            q = self.positions([0, 1, 24, 55], 16.01, 39.59, 20, method)
            self.assertEqual(len(set(q)), 20)
            self.assertTrue(all(16.01 <= x <= 39.59 for x in q))

    def test_schema(self):
        names = ["unused"] * 21 + ["object_pose_0", "object_pose_1"] + ["unused"] * 8
        info = {
            "features": {
                "observation.environment_state": {"names": names, "shape": [31]}
            }
        }
        self.assertEqual(index_pair(info), (22, 23))
        names[22] = "other"
        with self.assertRaises(ValueError):
            index_pair(info)

    def test_offline_roundtrip(self):
        for plans in json.loads(Path("choices.json").read_text()).values():
            for p in plans:
                starts = [p["cm"][str(k)] for k in p["before"]]
                for m in ["gap", "fixed"]:
                    self.assertEqual(
                        self.positions(starts, 16, 39.5, 4, m), p["targets"][m]
                    )

    def test_csv(self):
        args = [
            sys.executable,
            "recommend.py",
            "--csv",
            "example.csv",
            "--low",
            "16",
            "--high",
            "39.5",
        ]
        output = subprocess.run(args, capture_output=True, check=True, text=True).stdout
        self.assertEqual(
            [float(r["target_cm"]) for r in csv.DictReader(io.StringIO(output))],
            [39.5, 23.2, 16, 37.3],
        )


if __name__ == "__main__":
    unittest.main()
