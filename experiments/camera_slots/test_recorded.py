"""Evidence and alignment checks that run without the inference dependencies."""

import json
import unittest
from pathlib import Path

from recorded import EPISODES, VIEWS, frame_for, plan
from recorded_summary import check_recorded
from recount import check_pairs, read

ROOT = Path(__file__).resolve().parent


class RecordedTest(unittest.TestCase):
    def rows(self):
        return read(ROOT / "evidence/recorded.jsonl")

    def test_release(self):
        counts = check_pairs(read(ROOT / "evidence/paired.jsonl"))
        self.assertEqual(counts["pairs"], counts["planned"])
        self.assertEqual(
            counts["held_200ms"],
            dict(reference_only=7, black_only=0, both=0, neither=13),
        )
        self.assertEqual(
            counts["up_at_end"],
            dict(reference_only=5, black_only=0, both=0, neither=15),
        )
        self.assertEqual(
            counts["brief_grasp"],
            dict(reference_only=13, black_only=0, both=0, neither=7),
        )
        self.assertEqual(
            counts["pilot"], dict(reference_only=2, black_only=0, both=0, neither=2)
        )
        for k, v in counts["held_200ms"].items():
            self.assertEqual(v, counts["pilot"][k] + counts["additional"][k])
        self.assertEqual(check_recorded(self.rows())["windows"], 10)

    def test_replay_headlines(self):
        out = check_recorded(self.rows())
        arms = out["arm"]["comparison"]
        self.assertEqual(arms["black"]["changed"], 10)
        self.assertEqual(arms["black"]["larger_than_redraw"], 9)
        self.assertEqual(arms["black"]["higher_error_windows"], 10)
        self.assertEqual(
            out["gripper"]["comparison"]["black"]["higher_error_windows"], 9
        )
        self.assertAlmostEqual(arms["reference"]["mean_error"], 0.097071, places=5)
        self.assertAlmostEqual(arms["black"]["mean_error"], 0.226634, places=5)
        self.assertTrue(
            all(x > 0 for x in out["arm"]["black_error_change_by_episode"].values())
        )

    def test_no_double_counting(self):
        rows = self.rows()
        rows[0] = rows[1]
        self.assertRaises(AssertionError, check_recorded, rows)

    def test_missing_episode(self):
        self.assertRaises(AssertionError, check_recorded, self.rows()[:-2])

    def test_command_mismatch(self):
        rows = self.rows()
        rows[0]["tests"]["repeat"]["peak"][2] = 0.001
        self.assertRaises(AssertionError, check_recorded, rows)

    def test_impossible_error(self):
        rows = self.rows()
        rows[1]["agreement"]["black"]["gripper"] += 1e6
        self.assertRaises(AssertionError, check_recorded, rows)

    def test_bad_scale(self):
        rows = self.rows()
        rows[-1]["scale"][2] = 0
        self.assertRaises(AssertionError, check_recorded, rows)

    def test_nonfinite(self):
        rows = self.rows()
        rows[0]["tests"]["masked"]["arm"] = float("nan")
        self.assertRaises(AssertionError, check_recorded, rows)

    def test_distinct_draws(self):
        seeds = [s for ep, f, s in plan()]
        self.assertEqual(
            len(set(seeds + [s + 100000 for s in seeds])), 4 * len(EPISODES)
        )

    def test_two_timelines(self):
        meta = {"length": 30}
        for i, view in enumerate(VIEWS):
            prefix = "videos/" + view + "/"
            meta.update(
                {
                    prefix + "chunk_index": 0,
                    prefix + "file_index": i,
                    prefix + "from_timestamp": i,
                    prefix + "to_timestamp": i + 1,
                }
            )
        a, b = [frame_for(meta, k, 9) for k in VIEWS]
        self.assertTrue(a[0].endswith("000.mp4") and b[0].endswith("001.mp4"))
        self.assertEqual((a[1], b[1]), (9, 39))
        self.assertRaises(ValueError, frame_for, meta, VIEWS[1], 30)
        meta["videos/" + VIEWS[1] + "/from_timestamp"] += 1 / 60
        self.assertRaises(ValueError, frame_for, meta, VIEWS[1], 9)

    def test_manifest(self):
        manifest = json.loads((ROOT / "recorded_sources.json").read_bytes())
        self.assertEqual(
            manifest["base"], json.loads((ROOT / "sources.json").read_bytes())["base"]
        )
        for src in manifest.values():
            self.assertRegex(src["revision"], r"^[0-9a-f]{40}$")
            for name, (size, digest) in src["files"].items():
                self.assertGreater(size, 0)
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
                self.assertFalse(Path(name).is_absolute() or ".." in Path(name).parts)
