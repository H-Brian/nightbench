"""Negative checks for the camera evidence reader. No model downloads."""

import unittest
from pathlib import Path

from design import SCREEN, TRIAL, xy
from recount import check_pairs, check_run, check_screen, paired_counts, read, recount

DATA = Path(__file__).with_name("evidence")


class TestEvidence(unittest.TestCase):
    def test_identity_and_renamed_views(self):
        from mappings import compare

        wrist = "observation.images.wrist"
        other = "observation.images.camera3"
        key = "observation.images.camera2"
        self.assertEqual(compare([wrist], [wrist], {}), [])
        self.assertEqual(compare([key, other], [wrist], {wrist: key}), [other])
        self.assertEqual(compare([wrist], [wrist], {wrist: key}), [wrist])

    def test_coordinates(self):
        self.assertEqual(len(set(xy(k) for k in TRIAL)), 20)
        self.assertTrue(set(xy(k) for k in TRIAL).isdisjoint(xy(k) for k in SCREEN))
        self.assertRaises(ValueError, xy, 1)

    def test_reproduce(self):
        report = recount(DATA)
        self.assertEqual(report["scenes"], 12)
        self.assertEqual(report["degrees"]["black"]["changed"], 12)
        self.assertEqual(report["scripted_holds"], 20)
        self.assertEqual(report["degrees"]["removed"]["changed"], 0)
        self.assertEqual(report["audit"]["default"]["max_masked_pixel_effect"], 0.0)

    def test_reject_active_mask(self):
        rows = read(DATA / "screen.jsonl")
        rows[0]["trace"]["masked"]["available"][2] = True
        self.assertRaises(AssertionError, check_screen, rows)

    def test_reject_changed_control(self):
        rows = read(DATA / "screen.jsonl")
        rows[1]["tests"]["removed"]["peak"][0] = 1e-7
        self.assertRaises(AssertionError, check_screen, rows)

    def test_reject_peak_smaller_than_first(self):
        rows = read(DATA / "screen.jsonl")
        rows[2]["tests"]["black"]["peak"][1] = 0
        self.assertRaises(AssertionError, check_screen, rows)

    def test_reject_duplicate_seed(self):
        rows = read(DATA / "screen.jsonl")
        rows[3] = rows[2]
        self.assertRaises(AssertionError, check_screen, rows)

    def test_10_not_9(self):
        run = read(DATA / "control.jsonl")[0]["control"]
        run.update(longest_hold_steps=9, held_200ms=False)
        check_run(run, False)
        run.update(held_200ms=True)
        self.assertRaises(AssertionError, check_run, run, False)
        run.update(longest_hold_steps=10)
        check_run(run, False)

    def test_paired_counts(self):
        cases = [
            (False, False),
            (True, False),
            (True, False),
            (True, True),
            (False, True),
        ]
        rows = [dict(reference=dict(held=a), black=dict(held=b)) for a, b in cases]
        self.assertEqual(
            paired_counts(rows, "held"),
            dict(neither=1, both=1, reference_only=2, black_only=1),
        )

    def test_reject_unmatched_reset(self):
        self.assertRaises(
            AssertionError,
            check_pairs,
            [dict(seed=201, xy=xy(201), identical_reset=False)],
        )

    def test_reject_bad_digest(self):
        from io import BytesIO

        from fetch import _check

        self.assertRaises(ValueError, _check, BytesIO(b"test"), 4, "0" * 64)


if __name__ == "__main__":
    unittest.main()
