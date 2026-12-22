"""No weights or private inputs needed. Run with python -m unittest test_recount direction.test_results."""

import json
import unittest

import recount
from recount import R, read, summary


class Recount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = json.loads((R / "summary.json").read_text())
        cls.x = json.loads((R / "extra.json").read_text())

    def test_no_reuse(self):
        for k, n in [("bowls", 67), ("arm", 208), ("pens", 44), ("pens_reverse", 44)]:
            raw = json.loads((R / (k + ".json")).read_text())
            rows = raw["episodes"]
            self.assertEqual(n, len(set(r["key"] for r in rows)))
            seen = set()
            for f in raw["folds"]:
                if not f["reference"]:
                    continue
                self.assertFalse(set(f["reference"]) & set(f["test"]))
                self.assertFalse(seen & set(f["test"]))
                self.assertEqual(f["same_end"], 0)
                self.assertEqual(f["same_both"], 0)
                seen.update(f["test"])
            self.assertEqual(seen, {r["idx"] for r in rows})
        self.assertFalse(
            {r["idx"] for r in read("pens")} & {r["idx"] for r in read("pens_reverse")}
        )

    def test_recount(self):
        self.assertEqual(self.s, summary())

    def test_raw_counts(self):
        for name in (
            "arm",
            "bowls",
            "pens",
            "pens_reverse",
            "bowls_earlier",
            "bowls_no_corrections",
            "bowls_no_demo",
        ):
            s = self.s[name]
            rows = read(name)
            self.assertEqual(s["successful"], sum(r["y"] for r in rows))
            for method in rows[0]["scores"]:
                flags = [r["y"] for r in rows if r["scores"][method] < 0]
                m = s["by_method"][method]
                self.assertEqual(
                    (m["false_alarms"], m["failures_found"]),
                    (flags.count(1), flags.count(0)),
                )
            for methods, c in s["consensus"].items():
                m1, m2 = methods.split("+")
                decisions = [(r["scores"][m1], r["scores"][m2], r["y"]) for r in rows]
                self.assertEqual(
                    c["agree"]["false_alarms"],
                    sum(a < 0 and b < 0 and y for a, b, y in decisions),
                )
                self.assertEqual(
                    c["agree"]["abstain"], sum(a * b <= 0 for a, b, _ in decisions)
                )
                for q in c["matched_review"].values():
                    self.assertEqual(q["reviews"], c["agree"]["flagged"])
            self.assertEqual(
                len(
                    {q["reviews"] for q in s["budget"].values() if isinstance(q, dict)}
                ),
                1,
            )

    def test_history(self):
        a = json.loads((R / "history.json").read_text())
        self.assertEqual(
            [x["front_video_lfs_matches"] for x in a["sources"]], [7, 7, 7]
        )
        self.assertEqual(
            a["changes"], [[29, "success", "failure"], [30, "success", "failure"]]
        )
        self.assertEqual(self.x["old_labels"]["color"]["ranks"], [3, 4])
        self.assertEqual(self.x["old_labels"]["color+dinov2"]["flags"], [61])
        self.assertFalse({29, 30} & {x["idx"] for x in read("bowls_no_corrections")})
        self.assertEqual(len(self.s["bowls"]["reversals"]["color"]), 9)
        self.assertEqual(self.s["bowls"]["by_method"]["color"]["false_alarms"], 4)

    def test_small_sample(self):
        for counts in self.x["pen_references"].values():
            for method, s in counts.items():
                errors = [sum(x) for x in s["misses_false_flags"]]
                self.assertEqual(len(errors), 100)
                self.assertEqual(
                    (min(errors), max(errors), errors.count(0)),
                    (s["min"], s["max"], s["perfect"]),
                )
        self.assertEqual(self.x["pen_references"]["1"]["dinov2"]["max"], 21)
        for key in ("pens", "pens_reverse"):
            self.assertEqual(self.s[key]["by_method"]["dinov2"]["correct"], 44)

    def test_match_integrity(self):
        raw = read("arm")
        lookup = {r["idx"]: r for r in raw}
        matches = self.s["arm"]["matched_length"]["pairs"]
        self.assertEqual(len(matches), 10)
        self.assertEqual(len(set(i for p in matches for i in p)), 2 * len(matches))
        for a, b in matches:
            x, y = lookup[a], lookup[b]
            self.assertEqual([x["y"], y["y"]], [0, 1])
            for k in ["task", "policy"]:
                self.assertEqual(x[k], y[k])
            self.assertGreaterEqual(min(x["n"], y["n"]), 0.95 * max(x["n"], y["n"]))
        self.assertEqual(len(read("arm_saved")), 268)
        self.assertEqual(
            {r["key"] for r in raw} & {r["key"] for r in read("arm_saved")},
            {r["key"] for r in raw},
        )

    def test_direction_extension(self):
        rows = json.loads((R.parent / "direction" / "coverage.json").read_text())[
            "rows"
        ]
        self.assertTrue(all(r["predictions"]["still_quarters"] == 0 for r in rows))
        for label, n in [("success", 5), ("failure", 3), ("suboptimal", 6)]:
            self.assertEqual(
                sum(
                    r["predictions"]["quarters"] == r["direction"]
                    for r in rows
                    if r["label"] == label
                ),
                n,
            )

    def test_camera_window(self):
        timing = json.loads((R / "timing.json").read_text())
        self.assertEqual(len(timing["rows"]), 67)
        for x in timing["rows"]:
            g = x["grid"]
            self.assertEqual(len(g), 21)
            self.assertEqual(
                x["scores"]["raw_sustained"], max(min(g[i : i + 3]) for i in range(19))
            )
            self.assertEqual(x["scores"]["raw_any"], max(g))
            self.assertEqual(x["scores"]["raw_end"], g[-1])
        for mode, fp in [
            ("raw_end", 10),
            ("raw_1s", 8),
            ("raw_any", 3),
            ("raw_sustained", 3),
            ("marked_end", 4),
            ("marked_1s", 1),
        ]:
            flags = [x for x in timing["rows"] if x["scores"][mode] < 0]
            self.assertEqual(sum(x["y"] for x in flags), fp)
            self.assertTrue(all(x["marked"] for x in flags if x["y"]))
            self.assertEqual(len(flags), 23 + fp)
            self.assertEqual(timing["summary"][mode]["corrections_found"], [29, 30])
            self.assertEqual(timing["summary"][mode]["false_alarms"], fp)

    def test_rankings(self):
        for m, x in self.x["old_labels"].items():
            if "order" in x:
                self.assertEqual(len(set(x["order"])), 46)
                self.assertEqual(
                    [x["order"].index(i) + 1 for i in [29, 30]], x["ranks"]
                )
                self.assertEqual(x["order"][:5], x["first_five"])
        self.assertEqual(self.s["arm"]["budget"]["longest_first"]["failures_found"], 41)
        self.assertEqual(self.s["arm"]["budget"]["dinov2"]["failures_found"], 42)

    def test_disagreement(self):
        self.assertEqual(
            recount.consensus({"scores": {"one": -0.1, "two": 0.1}}, ["one", "two"]), 0
        )
        self.assertEqual(
            recount.consensus({"scores": {"one": -0.1, "two": 0}}, ["one", "two"]), 0
        )


if __name__ == "__main__":
    unittest.main()
