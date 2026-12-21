"""Small independent unit checks without training or media downloads."""

import math
import unittest

from alignment import ranges
from intervals import match


class Timing(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(
            match([0, 0.1, 0.2], [(100, 0.1), (101, 0.2)]), ([], [], {100: 1, 101: 2})
        )

    def test_duplicate(self):
        self.assertEqual(match([0, 1, 1, 2], [(0, 1)]), ([], [0], {}))

    def test_bad_clock(self):
        for times in ([1, 0], [], [math.inf]):
            with self.assertRaises(ValueError):
                match(times, [(1, 0)])

    def test_collision(self):
        self.assertEqual(match([0, 1], [(17, 0), (18, 0)]), ([], [17, 18], {}))

    def test_hole(self):
        self.assertEqual(
            match([0, 0.2], [(7, 0), (8, 0.1), (9, 0.2)]), ([8], [], {7: 0, 9: 1})
        )

    def test_drift(self):
        self.assertEqual(match([0, 1 + 2 / 15360], [(2, 1)]), ([2], [], {}))

    def test_limits(self):
        self.assertEqual(match([0], [(1, 0.0001)]), ([], [], {1: 0}))
        with self.assertRaises(ValueError):
            match([0], [(1, math.nan)])

    def test_compression(self):
        self.assertEqual(ranges([7, 5, 4, 7]), [[4, 5], [7, 7]])


if __name__ == "__main__":
    unittest.main()
