"""Small offline checks using synthetic text only."""

import unittest

from prepare_robofac import MASK


class TestRoboFAC(unittest.TestCase):
    def test_mask_all_known_phrases(self):
        self.assertEqual(
            MASK.sub("[MASK]", "Grasping errors and orientation deviation."),
            "[MASK] and [MASK].",
        )
        self.assertEqual(MASK.sub("[MASK]", "grasping a cube"), "grasping a cube")

if __name__ == "__main__":
    unittest.main()
