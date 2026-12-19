"""Offline checks for the motion and annotation reader."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from nightbench.mix_data import load_source


class MixDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "data").mkdir()
        (self.root / "meta/episodes").mkdir(parents=True)
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.info()

    def info(self, **extra):
        info = {"total_episodes": 1, "total_frames": 3, **extra}
        (self.root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")

    def write(self, query, file="data/a.parquet"):
        path = self.root / file
        path.unlink(missing_ok=True)
        self.db.sql(query).write_parquet(str(path))

    def rows(self, state="[i::FLOAT]", action="[(i+1)::FLOAT]", frame="i", extra=""):
        self.write(f"""SELECT 7 AS episode_index, {frame} AS frame_index,
                    {state} AS "observation.state", {action} AS action {extra}
                    FROM range(3) t(i)""")

    def test_cross_shard_order_and_metadata(self):
        self.rows()
        _, rows = load_source(self.root)
        self.assertFalse(rows[7]["constant"])
        self.assertEqual(rows[7]["annotations"], {})
        self.info(
            fps=30,
            features={
                "action": {"dtype": "float32", "shape": [1], "names": ["command"]},
                "observation.images.front": {"dtype": "video"},
            },
        )
        for file, bounds in [("a", "1,3"), ("b", "0,1")]:
            self.write(
                f"""SELECT 1 AS episode_index, i AS frame_index,
                [i::FLOAT] AS "observation.state", [(i+1)::FLOAT] AS action
                FROM range({bounds}) t(i) ORDER BY i DESC""",
                f"data/{file}.parquet",
            )
        schema, new = load_source(self.root)
        self.assertEqual(new[1], rows[7])
        self.assertEqual(schema["state_width"], 1)
        self.assertEqual(schema["action_names"], ["command"])
        self.assertEqual(schema["cameras"], ["observation.images.front"])

    def test_annotations_are_separate_from_motion(self):
        (self.root / "meta/tasks.jsonl").write_text(
            '{"task_index": 8, "task": "test instruction"}\n', encoding="utf-8"
        )
        self.rows(
            extra=', 8 AS task_index, i::FLOAT AS "next.reward", false AS "next.done"'
        )
        _, first = load_source(self.root)
        self.write(
            """SELECT 7 AS episode_index, ['test instruction'] AS tasks""",
            "meta/episodes/e.parquet",
        )
        self.rows(extra=', 42::FLOAT AS "next.reward", false AS "next.done"')
        _, second = load_source(self.root)
        self.assertEqual(first[7]["motion"], second[7]["motion"])
        a, b = first[7]["annotations"], second[7]["annotations"]
        self.assertEqual(a["tasks"], b["tasks"])
        self.assertNotIn("test instruction", json.dumps(a))
        self.assertEqual(a["next.done"], b["next.done"])
        self.assertNotEqual(a["next.reward"], b["next.reward"])

    def test_column_boundary_and_constant_stream(self):
        self.rows(state="[i::FLOAT]", action="[0::FLOAT, 1::FLOAT]")
        _, first = load_source(self.root)
        self.rows(state="[i::FLOAT, 0::FLOAT]", action="[1::FLOAT]")
        _, second = load_source(self.root)
        self.assertNotEqual(first[7]["motion"], second[7]["motion"])
        self.assertTrue(first[7]["constant"])

    def test_reject_bad_rows(self):
        for kwargs in [
            {"state": "[i::DOUBLE]"},
            {"state": "[NULL::FLOAT]"},
            {"state": "['Inf'::FLOAT]"},
            {"action": "[]::FLOAT[]"},
            {"action": "CASE WHEN i=0 THEN [1::FLOAT] ELSE [1::FLOAT,2::FLOAT] END"},
            {"frame": "i+1"},
            {"frame": "i%2"},
            {"frame": "i::FLOAT"},
        ]:
            self.rows(**kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_source(self.root)

    def test_reject_inconsistent_info(self):
        self.rows()
        for spec in [
            {"total_episodes": 2},
            {"total_frames": 4},
            {"fps": 0},
            {"features": {"action": {"shape": [2]}}},
            {"features": {"observation.state": {"names": ["x", "y"]}}},
        ]:
            self.info(**spec)
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                load_source(self.root)
