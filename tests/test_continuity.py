import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from nightbench.checks import motion, scan, skip_holds
from nightbench.cli import main
from nightbench.continuity import inspect


def ramp(start):
    x = np.arange(start, start + 12, dtype=np.float32)
    return np.column_stack([x, 2 * x, x + 0.25])


def joins(rows):
    result = inspect(rows, 2)
    json.dumps(result, allow_nan=False)
    return [(r["before"], r["after"]) for r in result["candidates"]]


class TestContinuity(unittest.TestCase):
    def test_permuted_and_unequal_width(self):
        self.assertEqual(
            joins({99: ramp(0), 5: ramp(12), 1: ramp(24)}), [(5, 1), (99, 5)]
        )
        self.assertEqual(joins({2: ramp(12), 8: ramp(0)}), [(8, 2)])

    def test_unrelated_single_short_tied_and_static(self):
        for data in [
            {0: ramp(0)},
            {0: ramp(0), 1: ramp(90)},
            {0: ramp(0)[:2], 1: ramp(2)},
            {0: ramp(0), 1: ramp(12), 2: ramp(12)},
            {0: np.ones((12, 3)), 1: np.ones((12, 3))},
        ]:
            self.assertEqual(joins(data), [])

    def test_reject_reset_and_command_jump(self):
        for command in (0, np.arange(12) + 100):
            second = ramp(12)
            second[:, 2] = command
            self.assertEqual(joins({0: ramp(0), 1: second}), [])

    def test_verified_hold_and_original_offsets(self):
        a, b = ramp(0), ramp(7)
        seq = {i: np.vstack([x, *([x[-1]] * 6)]) for i, x in enumerate((a, b))}
        self.assertFalse(motion(seq, 5))
        trimmed = skip_holds(seq, 6)
        link = motion(trimmed, 5)[0][2]
        self.assertEqual((link["before_start"], link["shared_frames"]), (7, 5))
        self.assertEqual(len(seq[0]), 18)
        for n in (-1, 7, 20):
            with self.assertRaises(ValueError):
                skip_holds(seq, n)
        self.assertEqual(inspect(seq, 2)["estimated_hold_frames"], 6)
        seq[1][-1, 2] += 1
        with self.assertRaises(ValueError):
            skip_holds(seq, 6)

    def test_short_overlap_after_declared_hold(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "meta").mkdir()
            (root / "meta/info.json").write_text(
                '{"total_frames":124,"total_episodes":2}'
            )
            with duckdb.connect() as db:
                db.sql("""SELECT e AS episode_index, f AS frame_index,
                    [v::FLOAT] AS "observation.state", [(v+0.25)::FLOAT] AS action
                    FROM (SELECT e,f,least(f,11)+7*e AS v
                    FROM range(2) t(e),range(62) s(f))""").write_parquet(
                    str(root / "data/all.parquet")
                )
            self.assertEqual(scan(root, "motion", 5)["overlapping_pairs"], 0)
            self.assertEqual(
                scan(root, "motion", trailing_hold=50)["overlapping_pairs"], 0
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(
                    main(
                        [
                            "check",
                            tmp,
                            "--method",
                            "motion",
                            "--minimum",
                            "5",
                            "--trailing-hold",
                            "50",
                        ]
                    ),
                    0,
                )
            report = json.loads(out.getvalue())
            self.assertEqual(report["overlapping_pairs"], 1)
            self.assertEqual(report["ignored_trailing_rows_per_episode"], 50)
            self.assertEqual(report["links"][0]["evidence"][0]["before_start"], 7)
            with self.assertRaises(ValueError):
                scan(root, "video", trailing_hold=50)

    def test_cli_review_separate_from_overlap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "meta").mkdir()
            (root / "meta/info.json").write_text(
                '{"total_frames":24,"total_episodes":2}'
            )
            with duckdb.connect() as db:
                db.sql("""SELECT i//12 AS episode_index, i%12 AS frame_index,
                    [i::FLOAT, (2*i)::FLOAT] AS "observation.state", [(i+0.25)::FLOAT] AS action
                    FROM range(24) t(i)""").write_parquet(
                    str(root / "data/all.parquet")
                )
            split = root / "split.json"
            split.write_text('{"train":[1],"evaluation":[0]}')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["continuity", tmp, "--split", str(split)]), 0)
            result = json.loads(out.getvalue())
            self.assertEqual(result["crossing_candidates"], [[0, 1]])
            self.assertNotIn("proposal", result)
            self.assertEqual(scan(root, "motion")["overlapping_pairs"], 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    main(["check", tmp, "--method", "motion", "--trailing-hold", "2"]),
                    2,
                )
                split.write_text('{"train":[0],"evaluation":[2]}')
                self.assertEqual(main(["continuity", tmp, "--split", str(split)]), 2)
