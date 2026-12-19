import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from nightbench.checks import check, combine, motion, propose, scan, trajectories
from nightbench.cli import main
from nightbench.demo import demo


class TestChecks(unittest.TestCase):
    def test_demo(self):
        r = demo()
        self.assertEqual(r["groups"], [[0, 1], [2]])
        self.assertEqual(r["assessment"]["evaluation_with_direct_overlap"], [1])
        v, m = r["links"][0]["evidence"]
        self.assertEqual(
            [v["start_frame"], v["end_exclusive"], m["shared_frames"]], [20, 30, 10]
        )

    def test_motion_threshold(self):
        a = np.arange(40, dtype=np.float32).reshape(20, 2)
        seq = {5: a[:14], 2: a[5:]}
        self.assertEqual(motion(seq, 9)[0][2]["shared_frames"], 9)
        self.assertFalse(motion(seq, 10))
        with self.assertRaises(ValueError):
            motion(seq, 1)

    def test_stationary_and_full_duplicates(self):
        a = np.ones((40, 2), dtype=np.float32)
        self.assertEqual(motion({1: a, 2: a.copy()}, 9), [])
        a[:, 0] = np.arange(40)
        self.assertEqual(motion({1: a, 2: a.copy()}, 9), [])

    def test_component_and_direct_are_different(self):
        r = combine({0, 1, 2, 3}, [(0, 1, {}), (1, 2, {})])
        a = check(r, {"train": [0], "evaluation": [1, 2]})
        self.assertEqual(a["evaluation_with_direct_overlap"], [1])
        self.assertEqual(a["evaluation_connected_to_training"], [1, 2])
        self.assertEqual(a["unassigned_count"], 1)
        self.assertFalse(
            check(r, propose(r, 0.3, 101))["evaluation_connected_to_training"]
        )

    def test_unsplittable(self):
        with self.assertRaises(ValueError):
            propose(combine({0, 1}, [(0, 1, {})]), 0.2, 0)

    def test_malformed_splits(self):
        r = combine({0, 1}, [])
        for key in ([], [1, 1], [2], [True], "1", None):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(r, {"train": [0], "evaluation": key})
        self.assertEqual(
            check(r, {"train": [1], "evaluation": [1]})["same_episode"], [1]
        )

    def test_bad_frame_numbers(self):
        with TemporaryDirectory() as t, duckdb.connect() as db:
            path = Path(t) / "bad.parquet"
            db.sql("""SELECT 0 episode_index, i AS frame_index,
                [1.0::FLOAT] AS "observation.state", [2.0::FLOAT] AS action
                FROM (VALUES (0),(2)) a(i)""").write_parquet(str(path))
            with self.assertRaises(ValueError):
                trajectories([path])


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        p = self.root / "meta/episodes"
        p.mkdir(parents=True)
        self.info = self.root / "meta/info.json"
        self.info.write_text('{"fps":30,"total_episodes":5}')
        with duckdb.connect() as db:
            db.sql("""SELECT i AS episode_index, ch AS "videos/front/chunk_index",
                f AS "videos/front/file_index", a/30.0 AS "videos/front/from_timestamp",
                b/30.0 AS "videos/front/to_timestamp" FROM (VALUES
                (10,0,0,0,31),(11,0,0,30,70),(12,0,0,70,80),
                (13,0,1,0,31),(14,1,0,0,31)) t(i,ch,f,a,b)""").write_parquet(
                str(p / "a.parquet")
            )

    def test_touching_intervals_and_different_files(self):
        r = scan(self.root)
        self.assertEqual(r["groups"], [[10, 11], [12], [13], [14]])

    def test_fail_on_exposure(self):
        p = self.root / "split.json"
        for episode, code in [(10, 1), (11, 1), (12, 0), (99, 2)]:
            p.write_text(json.dumps({"train": [10], "evaluation": [episode]}))
            with (
                self.subTest(episode=episode),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    main(
                        [
                            "check",
                            str(self.root),
                            "--split",
                            str(p),
                            "--fail-on-overlap",
                        ]
                    ),
                    code,
                )

    def test_no_silent_partial_scan(self):
        with self.assertRaises(ValueError):
            scan(self.root, "both")
        for info in [
            {"fps": 30, "total_episodes": 6},
            {"total_episodes": 5, "fps": 0},
            {
                "total_episodes": 5,
                "fps": 30,
                "features": {"front": {"dtype": "video", "info": {"video.fps": 15}}},
            },
        ]:
            self.info.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                scan(self.root)
