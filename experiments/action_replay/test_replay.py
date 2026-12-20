import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fetch import checked_copy
from precision import replay_stats
from replay import measurements, probe_states
from summarize import STEP, embed, load, summarize, validate


class ReplayTests(unittest.TestCase):
    def test_probe_changes_only_selected_coordinate(self):
        for v in [0.0, STEP]:
            s = np.zeros(12, np.float32)
            s[3] = v
            labels, states = probe_states(s, [0.0, STEP])
            self.assertEqual(len(labels), 15)
            np.testing.assert_array_equal(states[0], states[1])
            self.assertEqual(states[2, 3], STEP - v)
            for (_, i, d), x in zip(labels[2:], states[2:]):
                self.assertEqual(np.flatnonzero(x != s).tolist(), [i])
                self.assertAlmostEqual(x[i] - s[i], d)
        with self.assertRaises(ValueError):
            probe_states(s, [0.0, 1.0])

    def test_predictions_vs_targets(self):
        prediction = np.ones((2, 100, 6))
        prediction[1, 0, 3] = 7
        out = measurements(prediction, np.zeros((100, 6)))
        self.assertEqual(out["first_change"][1], 1)
        self.assertEqual(out["joint_9_change"][1], 6)
        self.assertEqual(out["first_error"][1], 2)
        self.assertAlmostEqual(out["plan_change"][1], 0.01)
        self.assertAlmostEqual(out["plan_error"][1], 1.01)
        with self.assertRaises(ValueError):
            measurements(prediction, np.zeros((99, 6)))
        prediction[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            measurements(prediction, np.zeros((100, 6)))

    def test_artificial_spread(self):
        x = np.full((589, 12), np.float32(-0.5714285969734192))
        # Different episode lengths round the means of identical values differently.
        _, _, _, sigma = replay_stats(x, [300, 289])
        self.assertTrue((sigma > 0).all())
        self.assertTrue((x.std(axis=0, dtype=np.float64) == 0).all())
        with self.assertRaises(ValueError):
            replay_stats(x, [500])

    def test_digest(self):
        h = hashlib.sha256(b"abc").hexdigest()
        dst = io.BytesIO()
        checked_copy(io.BytesIO(b"abc"), 3, h, dst)
        self.assertEqual(dst.getvalue(), b"abc")
        for b in [b"ab", b"abcd", b"abC"]:
            with self.assertRaises(ValueError):
                checked_copy(io.BytesIO(b), 3, h)

    def test_pairs(self):
        rows = load(Path(__file__).with_name("replay.csv"))
        validate(rows)
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        with self.assertRaises(ValueError):
            validate(rows[:-1] + rows[:1])
        with self.assertRaises(ValueError):
            validate([dict(rows[0], first_error=float("inf"))] + rows[1:])
        with self.assertRaises(ValueError):
            validate([dict(rows[0], joint_7_change=500)] + rows[1:])
        with self.assertRaises(ValueError):
            validate([rows[0], dict(rows[1], plan_error=9)] + rows[2:])
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "x.html"
            path.write_text("const records=__ROWS__;\n")
            embed(path, rows)
            old = path.read_bytes()
            embed(path, rows)
            self.assertEqual(old, path.read_bytes())
        # An extreme episode must not dominate the median.
        for r in rows:
            if r["condition"] == "step" and r["index"] == 4:
                r["first_error"] = (r["episode"] if r["episode"] != 15 else 9999) + (
                    2 if r["offset"] > 0 else 0
                )
        self.assertEqual(summarize(rows)["step_4"]["first_error"], 8.5)


if __name__ == "__main__":
    unittest.main()
