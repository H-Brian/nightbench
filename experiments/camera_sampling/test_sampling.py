"""Offline checks. Two small video tests also run when PyAV and NumPy are present."""
import hashlib
import io
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from inspect_pair import decide, inspect, samples, vote
from recount import HERE, counts, load
from sources import verify


class Sampling(unittest.TestCase):
    def test_nested(self):
        self.assertEqual(samples(100, 5), [10, 30, 50, 70, 90])
        for n in (10, 11, 191, 206, 404):
            self.assertEqual(samples(n, 9)[::4], samples(n, 3))
            self.assertEqual(samples(n, 9)[::2], samples(n, 5))
        with self.assertRaises(ValueError):
            samples(9, 5)

    def test_compare(self):
        self.assertEqual(vote(3, 3), "uncertain")
        self.assertEqual(decide({3: (1, 0), 5: (1, 1), 9: (1, 0)}), "uncertain")
        self.assertEqual(decide({3: (1, 0), 5: (0, 1), 9: (1, 0)}), "uncertain")
        for x in (float("nan"), float("inf"), -1, 256):
            with self.assertRaises(ValueError):
                vote(x, 1)

    def test_saved(self):
        for task, correct, primary, agree in (
            ("eraser", (15, 20, 19, 16), (19, 1, 0, 0), (15, 0, 0, 5)),
            ("lift", (32, 32, 32, 32), (32, 0, 0, 0), (32, 0, 0, 0)),
            ("box", (50, 50, 50, 50), (50, 0, 0, 0), (50, 0, 0, 0)),
        ):
            rows = load(task)
            self.assertEqual(counts(rows, "even5"), primary)
            self.assertEqual(counts(rows, "agree"), agree)
            self.assertEqual(tuple(counts(rows, f"even{i}")[0] for i in (2, 3, 5, 9)), correct)
            for (_, label), (_, values) in rows.items():
                if label == "even5":
                    self.assertEqual(vote(*values[192]), vote(*values[307200]))

    def test_timing_and_exclusions(self):
        lift = load("lift")
        self.assertEqual(counts(lift, "start5")[0], 0)
        self.assertEqual(counts(lift, "start35")[0], 32)
        self.assertEqual(counts(load("box"), "even5", exclude=(17, 35, 41)), (47, 0, 0, 0))

    def test_duplicate(self):
        lines = (HERE / "lift.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "duplicated.csv"
            p.write_text("".join(lines + [lines[1]]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load("lift", p)

    def test_source_check(self):
        digest = hashlib.sha256(b"pinned").hexdigest()
        verify(io.BytesIO(b"pinned"), 6, digest)
        for value in (b"pinn", b"pinned!", b"edited"):
            with self.assertRaises(ValueError):
                verify(io.BytesIO(value), 6, digest)


@unittest.skipUnless(find_spec("av") and find_spec("numpy"), "Install av and numpy for video checks")
class Clips(unittest.TestCase):
    @staticmethod
    def clip(path, motion, length=20):
        import av
        import numpy as np

        with av.open(str(path), mode="w") as output:
            stream = output.add_stream("mpeg4", rate=20)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for i in range(length):
                rgb = np.full((48, 64, 3), 230 - 10 * i if motion else 70, dtype=np.uint8)
                output.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            output.mux(stream.encode())
        return path

    def test_swap_and_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            moving = self.clip(Path(d) / "moving.mp4", True)
            fixed = self.clip(Path(d) / "fixed.mp4", False)
            self.assertIn("agrees", inspect(moving, fixed)["hint"])
            self.assertIn("reversal", inspect(fixed, moving)["hint"])
            self.assertIn("Uncertain", inspect(moving, moving)["hint"])

    def test_unequal_lengths(self):
        with tempfile.TemporaryDirectory() as d:
            short = self.clip(Path(d) / "a.mp4", True, 19)
            full = self.clip(Path(d) / "b.mp4", False)
            with self.assertRaisesRegex(ValueError, "same frame rate"):
                inspect(short, full)


if __name__ == "__main__":
    unittest.main()
