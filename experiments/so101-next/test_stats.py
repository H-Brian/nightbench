"""Small deterministic checks for scoring and paired inference."""

import numpy as np
import unittest
from audit import score, compare, check_choices, B, N


class StatisticsTests(unittest.TestCase):
    def test_holds(self):
        h = np.zeros((5, 226))
        g = np.zeros_like(h)
        h[1] = 0.08
        h[2:] = 0.050001
        g[2, 20:30] = 1
        g[3, -9:] = 1
        g[4, -10:] = 1
        np.testing.assert_equal(
            score(h, g),
            [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]],
        )

    def test_false_signal(self):
        h = np.zeros((1, 226))
        h[0, -1] = 0.05
        g = np.zeros_like(h)
        g[0, -1] = 1
        with self.assertRaises(AssertionError):
            score(h, g)

    def test_block_pairs(self):
        a = np.ones((B, N, 4), dtype=int)
        b = a.copy()
        b[:, 0, :] = 0
        draw = B * np.eye(B, dtype=int)
        result = compare(a, b, draw)
        np.testing.assert_equal(result["interval"], np.full((4, 2), 100 / N))
        self.assertEqual(result["wins"], [B] * 4)
        self.assertEqual(result["losses"], [0] * 4)
        self.assertEqual(result["gains"], [B] * 4)
        self.assertEqual(compare(a, a, draw)["ties"], [B] * 4)

    def test_recordings(self):
        c, offsets, old = check_choices()
        from verify_tables import check_collection

        good = check_collection(c)
        self.assertEqual(len(good), 440)
        self.assertEqual(len(good) - sum(good.values()), 9)
        self.assertEqual(
            set(good),
            {
                k
                for group in c["new"]
                for m in ["gap", "fixed", "random"]
                for k in group[m]
            },
        )


if __name__ == "__main__":
    unittest.main()
