"""Command-level checks on small synthetic LeRobot folders."""

import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from nightbench.cli import main
from nightbench.mix import mix


class MixTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)

    def dataset(self, name, episodes, *, reward=None, fps=30):
        """Tuples describe episode ID, first position and length."""
        root = self.base / name
        (root / "meta").mkdir(parents=True)
        (root / "data").mkdir()
        info = {
            "total_frames": sum(e[2] for e in episodes),
            "total_episodes": len(episodes),
            "fps": fps,
        }
        (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
        rows = ",".join(str(e) for e in episodes)
        label = "" if reward is None else f', {reward}::FLOAT AS "next.reward"'
        self.db.sql(f"""
            SELECT id AS episode_index, i AS frame_index,
                   [(pos + i)::FLOAT] AS "observation.state",
                   [(pos + 1 + i)::FLOAT] AS action {label}
            FROM (VALUES {rows}) AS e(id, pos, n), range(n) AS frames(i)
        """).write_parquet(str(root / "data/rows.parquet"))
        return root

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main(["mix", *map(str, args)])
        return status, out.getvalue(), err.getvalue()

    def test_reordered_sources_keep_all_occurrences(self):
        a = self.dataset("a", [(7, 0, 3), (8, 10, 6)])
        b = self.dataset("b", [(30, 0, 3), (7, 40, 5), (2, 0, 3)])
        r = mix([a, b])
        self.assertEqual([s["new_episode_ids"] for s in r["sources"]], [[7, 8], [7]])
        self.assertEqual(r["training"]["repeat_entries"], 2)
        self.assertEqual(r["training"]["repeated_motions"], 1)
        self.assertAlmostEqual(r["training"]["repeated_draw_share"], 3 / 5)
        self.assertAlmostEqual(r["training"]["repeated_share_if_unique"], 1 / 3)
        self.assertEqual(
            r["matches"][0]["occurrences"],
            [
                {"source": "train_1", "episode": 7},
                {"source": "train_2", "episode": 2},
                {"source": "train_2", "episode": 30},
            ],
        )
        flipped = mix([b, a])
        self.assertEqual(flipped["training"], r["training"])
        self.assertEqual(flipped["sources"][1]["new_episode_ids"], [8])
        frames = mix([a, b], sampling="frame")["training"]
        self.assertAlmostEqual(frames["repeated_draw_share"], 9 / 20)
        self.assertAlmostEqual(frames["repeated_share_if_unique"], 3 / 14)
        self.assertNotIn(str(self.base), json.dumps(r))

    def test_split_exposure_and_export(self):
        a = self.dataset("a", [(0, 1, 4), (1, 5, 4)])
        b = self.dataset("b", [(9, 1, 4), (10, 8, 4)])
        c = self.dataset("c", [(10, 1, 4), (8, 8, 4)])
        csv_path = self.base / "review.csv"
        args = [a, "--evaluation", b, "--evaluation", c, "--fail-on-overlap"]
        code, out, err = self.cli(*args, "--csv", csv_path)
        self.assertEqual((code, err), (1, ""))
        result = json.loads(out)
        self.assertEqual(result["training"]["repeated_motions"], 0)
        self.assertEqual(result["evaluation"]["exposed_episodes"], 2)
        self.assertEqual(result["evaluation"]["exposed_motions"], 1)
        self.assertEqual(result["sources"][1]["exposed_episode_ids"], [9])
        self.assertEqual(result["sources"][2]["exposed_episode_ids"], [10])
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            [r["review"] for r in rows],
            [
                "split_overlap",
                "first",
                "split_overlap",
                "evaluation_repeat",
                "evaluation_repeat",
                "split_overlap",
            ],
        )
        self.assertEqual(self.cli(a, b, "--fail-on-overlap", "--evaluation", c)[0], 1)
        self.assertEqual(self.cli(a, b)[0], 0)
        saved = csv_path.read_bytes()
        self.assertEqual(self.cli(a, b, "--csv", csv_path)[0], 2)
        self.assertEqual(csv_path.read_bytes(), saved)

    def test_no_overlap_for_shared_ids_or_partial_cuts(self):
        a = self.dataset("a", [(0, 1, 30)])
        b = self.dataset("b", [(0, 5, 30)])
        code, out, _ = self.cli(
            a, "--evaluation", b, "--fail-on-overlap", "--format", "text"
        )
        self.assertEqual(code, 0)
        self.assertIn("0 of 1", out)
        self.assertEqual(mix([a, b])["matches"], [])

    def test_variants_and_missing_annotations(self):
        a = self.dataset("a", [(3, 2, 5)], reward=0)
        b = self.dataset("b", [(0, 2, 5)], reward=1, fps=15)
        c = self.dataset("c", [(0, 2, 5)])
        match = mix([a, b, a, c])["matches"][0]
        self.assertEqual(
            match["variants"], {"fps": [1, 2, 1, 1], "next.reward": [1, 2, 1, None]}
        )
        self.assertIn("next.reward", match["unavailable_in_some"])

    def test_filtered_clips_are_visible(self):
        a = self.dataset("a", [(3, 2, 1)])
        r = mix([a], [a])
        self.assertEqual(r["evaluation"]["excluded_episodes"], 1)
        self.assertEqual(r["training"]["distinct_motions"], 0)
        self.assertIsNone(r["training"]["repeated_share_if_unique"])
        self.assertEqual(r["matches"], [])
        self.assertEqual(r["sources"][0]["excluded_episode_ids"], [3])

    def test_invalid_inputs(self):
        a = self.dataset("a", [(0, 1, 2)])
        self.assertEqual(self.cli(a)[0], 2)
        self.assertEqual(self.cli(a, self.base / "missing")[0], 2)
        with self.assertRaises(ValueError):
            mix([a, a], sampling="unknown")
        with self.assertRaises(SystemExit) as error:
            self.cli(a, a, "--fail-on-overlap")
        self.assertEqual(error.exception.code, 2)
