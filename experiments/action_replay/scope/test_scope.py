"""Local synthetic checks. No model or recordings needed."""

import unittest

import numpy as np
from scope_probe import check, select


def summary(a):
    return {
        **{k: getattr(a, k)(axis=0) for k in ("min", "max", "mean", "std")},
        "count": [len(a)],
    }


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([0, 0, 1, 1])
        self.x = np.array([[1.0, 2.0], [1.0, 4.0], [6.0, 3.0], [1.0, 2.0]])
        self.mask = select(self.ids, [0])
        self.full = summary(self.x)
        self.training = summary(self.x[self.mask])

    def probe(self, saved):
        return check(self.x, self.mask, saved, self.full, ["fixed", "moving"], True)

    def test_full_stats(self):
        result = self.probe(self.full)
        self.assertEqual(result["outside_selected_range"], [0])
        self.assertEqual(result["constant_in_selection"], [0])
        self.assertTrue(result["matches_published_float32"])
        self.assertTrue(result["full"]["bounds_match"])
        self.assertFalse(result["selected"]["count_matches"])
        self.assertEqual(result["per_channel"][0]["selected"]["std"], 0)

    def test_selected_stats(self):
        result = self.probe(self.training)
        self.assertEqual(result["outside_selected_range"], [])
        self.assertTrue(result["selected"]["bounds_match"])
        self.assertEqual(result["selected"]["max_abs_std_diff"], 0)
        self.assertFalse(result["matches_published_float32"])

    def test_moments_distinguish_equal_support(self):
        result = self.probe({**self.full, "mean": [0, 0]})
        self.assertTrue(result["full"]["bounds_match"])
        self.assertFalse(result["matches_published_float32"])
        self.assertGreater(result["full"]["max_abs_mean_diff"], 0)

    def test_selection(self):
        self.assertTrue(select(self.ids, None).all())
        for bad in ([], [0, 0], [1, 2], [True], ["1"], [-1]):
            with self.subTest(ids=bad), self.assertRaises(ValueError):
                select(self.ids, bad)

    def test_invalid_stats(self):
        for bad in (
            {"std": [-1, 0]},
            {"max": [0, 4]},
            {"min": [0]},
            {"count": [0]},
            {"mean": [np.inf, 4]},
        ):
            with self.subTest(fields=bad), self.assertRaises(ValueError):
                self.probe({**self.full, **bad})
