"""Offline checks. No third-party dependencies or network reads."""

import hashlib
import unittest

from endpoint_audit import endpoints
from recount import load, majority, report, sessions
from verify import checked


class EndpointTests(unittest.TestCase):
    def test_policy_valid_and_stored_are_distinct(self):
        self.assertEqual(
            endpoints([0, 1, 1, 1], [1, 1, 1, 0], 2),
            dict(policy_steps=2, first_done_inclusive_count=2, valid_steps=3,
                 stored_steps=4, extra_valid_rows=1, review=True),
        )

    def test_no_done_and_padded_done(self):
        result = endpoints([0, 0, 1], [1, 1, 0], 2)
        self.assertIsNone(result["first_done_inclusive_count"])
        self.assertFalse(result["review"])

    def test_distinct_done_requires_review(self):
        self.assertTrue(endpoints([1, 1], [1, 1], 2)["review"])

    def test_bad_inputs(self):
        for args in (
            ([], [], 1), ([1], [1, 1], 1), ([0, 2], [1, 1], 1),
            ([0, 0, 1], [1, 0, 1], 1), ([1, 0], [1, 1], 1),
            ([1, 1], [1, 0], 2), ([1], [1], 0), ([1], [1], True),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                endpoints(*args)

    def test_reject_modified_bytes(self):
        with self.assertRaises(ValueError):
            checked(b"changed", hashlib.sha256(b"expected").hexdigest())


class RecountTests(unittest.TestCase):
    def test_vote_before_majority(self):
        example = {"checklist": "YYn YyY nyy"}
        self.assertEqual(sessions(example, "checklist"), [False, True, False])
        self.assertFalse(majority(example, "checklist"))
        with self.assertRaises(ValueError):
            sessions({"ordinary": "Y ? n"}, "ordinary")

    def test_gripper(self):
        rows = load()
        result = report(rows)["gripper"]
        self.assertEqual(result["marker"]["changed_flags"], [8, 35, 36, 44, 46, 48])
        self.assertEqual(result["nut"]["changed_flags"], [])
        self.assertEqual([r["longer_valid"] for r in result.values()], [31, 36])
        self.assertEqual([r["reopen_by_task_stop"] for r in result.values()], [9, 28])
        self.assertEqual([r["reopen_by_valid_end"] for r in result.values()], [15, 28])
        self.assertEqual(sum(int(r["stored_steps"]) for r in rows), 24181)
        for row in rows:
            if row["policy_flag"] != row["valid_flag"]:
                self.assertEqual((row["policy_flag"], row["valid_flag"]), ("0", "1"))

    def test_visual(self):
        results = report(load())
        self.assertEqual(results["visual_attempts"], 70)
        self.assertEqual(results["recorded_successes"], 37)
        self.assertEqual(results["timeouts_excluded_from_visual_scoring"], 30)
        self.assertEqual(results["checklist_switches"], 2)
        scores = results["visual"]
        for name, matches, false_passes in (
            ("ordinary", 64, 6), ("checklist", 64, 5),
            ("definition", 54, 0), ("definition_later", 70, 0),
        ):
            self.assertEqual(scores[name]["matches"], matches)
            self.assertEqual(scores[name]["false_passes"], false_passes)
        self.assertEqual(scores["definition_later"]["session_matches"], [70, 69, 69])


if __name__ == "__main__":
    unittest.main()
