import unittest
import numpy as np
from run import valid, train, digest, student, INDEX, ANCHORS, HORIZON


class Checks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.sel = np.arange(18) < 6
        self.place = np.arange(18) >= 12
        self.obs = rng.uniform(0.14, 0.32, (18, 4, 2))
        self.commands = rng.normal(size=(18, 226, 6))

    def masks(self, cut):
        return [
            valid(self.sel, self.place, cut, r)
            for r in ("keep", "mask", "placebo", "sham")
        ]

    def test_window_by_window(self):
        for cut, removed in [(136, [0, 0, 40, 90]), (96, [4, 30, 80, 0])]:
            keep, mask, placebo, sham = self.masks(cut)
            self.assertEqual((keep[0] & ~mask[0]).sum(1).tolist(), removed)
            np.testing.assert_array_equal(keep, sham)
            np.testing.assert_array_equal(mask.sum(0), placebo.sum(0))
            self.assertTrue((mask <= keep).all() and (placebo <= keep).all())
            self.assertFalse((mask & self.sel[:, None, None] & (INDEX >= cut)).any())
            self.assertEqual(keep.any(2).sum(), 72 if cut == 136 else 66)

    def test_corrupt_hidden_targets(self):
        for cut in (96, 136):
            keep, mask, _, _ = self.masks(cut)
            y = self.commands.copy()
            y[self.sel, cut:] += 1000
            x = self.obs
            model = train(x, self.commands, mask)
            self.assertEqual(digest(model), digest(train(x, y, mask)))
            self.assertNotEqual(
                digest(train(x, self.commands, keep)), digest(train(x, y, keep))
            )
            for a in ANCHORS:
                out = student(model, [0.25, -0.02], a)
                self.assertTrue(np.isfinite(out).all())
                self.assertEqual(out.shape, (HORIZON, 6))

    def test_boundary_and_empty(self):
        mask = self.masks(126)[0]
        self.assertFalse(mask[self.sel, 3].any())
        with self.assertRaises(ValueError):
            valid(self.sel, self.sel, 136, "placebo")
        with self.assertRaises(ValueError):
            train(self.obs, self.commands, np.zeros_like(mask))

    def test_constant_reconstruction(self):
        y = np.full_like(self.commands, 0.37)
        x = self.obs.copy()
        x[:, :, 1] = 0
        model = train(x, y, self.masks(136)[1])
        for a in ANCHORS:
            np.testing.assert_allclose(student(model, [0.24, 0], a), 0.37, atol=1e-12)

    def test_target_replanning(self):
        # Observations are live at every phase. Changing the final one changes the output.
        m = train(self.obs, self.commands, self.masks(136)[0])
        self.assertFalse(
            np.array_equal(student(m, [0.20, 0], 126), student(m, [0.21, 0], 126))
        )


if __name__ == "__main__":
    unittest.main()
