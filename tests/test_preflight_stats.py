"""Exercise the local constant-channel preflight with synthetic Parquet files."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from nightbench.preflight_stats import check_stats


class ConstantStatsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "meta").mkdir()
        (self.root / "data").mkdir()
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        self.info = {
            "codebase_version": "v3.0",
            "total_frames": 4,
            "total_episodes": 2,
            "features": {
                "observation.state": {"dtype": "float32", "shape": [2]},
                "action": {"dtype": "float32", "shape": [1]},
            },
        }
        self.stats = {
            "observation.state": {"std": [0.1, 0.0], "count": [4]},
            "action": {"std": [1e-16], "count": [4]},
        }
        self.path = self.root / "meta/stats.json"
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.stats), encoding="utf-8")

    def rows(
        self,
        episode="i//2",
        frame="i%2",
        state="[i::FLOAT, 2::FLOAT]",
        action="[3::FLOAT]",
        bounds="0,4",
        filename="a.parquet",
    ):
        path = self.root / "data" / filename
        path.unlink(missing_ok=True)
        self.db.sql(f"""SELECT {episode} AS episode_index, {frame} AS frame_index,
                    {state} AS "observation.state", {action} AS action
                    FROM range({bounds}) t(i) ORDER BY i DESC""").write_parquet(
            str(path)
        )

    def result(self, status):
        report = check_stats(self.root, self.info)
        self.assertEqual(report["id"], "constant_stats")
        self.assertEqual(report["status"], status, report)
        self.assertNotIn(str(self.root), json.dumps(report, allow_nan=False))
        if status not in ("clear", "review"):
            self.assertEqual(report["details"], {})
        return report["details"]

    def test_state_and_command_flags_are_zero_based(self):
        self.rows(state="[0.1::FLOAT, 0::FLOAT]")
        self.assertEqual(
            self.result("review"),
            {
                "frames": 4,
                "episodes": 2,
                "channels": 3,
                "constant_channels": 3,
                "flagged_channels": 2,
                "findings": [
                    {"feature": "observation.state", "index": 0, "saved_std": 0.1},
                    {"feature": "action", "index": 0, "saved_std": 1e-16},
                ],
            },
        )

    def test_rounded_saved_extrema_and_per_episode_holds_do_not_trigger(self):
        self.stats["observation.state"].update(min=[1, 2], max=[1, 2])
        self.save()
        for filename, bounds in [("a.parquet", "2,4"), ("b.parquet", "0,2")]:
            self.rows(
                state="[(1 + (i//2)*1e-7)::FLOAT, 2::FLOAT]",
                action="[(i//2)::FLOAT]",
                bounds=bounds,
                filename=filename,
            )
        details = self.result("clear")
        self.assertEqual(details["constant_channels"], 1)
        self.assertEqual(details["findings"], [])

    def test_last_batch_changes_the_result(self):
        self.info.update(total_frames=4097, total_episodes=1)
        for spec in self.stats.values():
            spec["count"] = [4097]
        self.save()
        self.rows(episode="0", frame="i", action="[(i//4096)::FLOAT]", bounds="0,4097")
        self.result("clear")

    def test_missing_or_broken_inputs_never_clear(self):
        self.result("skipped")
        self.rows()
        self.path.unlink()
        self.result("skipped")
        self.path.write_text("{", encoding="utf-8")
        self.result("error")
        self.save()
        (self.root / "data/b.parquet").write_bytes(b"broken")
        self.result("error")

    def test_reject_incomplete_or_duplicate_rows(self):
        for change in [
            {"bounds": "0,3"},
            {"bounds": "0,5"},
            {"episode": "0", "frame": "i"},
            {"episode": "i//2 + 1"},
            {"frame": "0"},
            {"frame": "i"},
            {"frame": "NULL::INT"},
            {"state": "NULL::FLOAT[]"},
            {"state": "[NULL::FLOAT, i::FLOAT]"},
            {"action": "['NaN'::FLOAT]"},
            {"action": "['Inf'::FLOAT]"},
            {"action": "CASE WHEN i=3 THEN []::FLOAT[] ELSE [0::FLOAT] END"},
        ]:
            with self.subTest(change=change):
                self.rows(**change)
                self.result("uncertain")

    def test_schema_checked_before_cross_shard_cast(self):
        self.rows(bounds="0,2")
        self.rows(bounds="2,4", filename="b.parquet", action="[3::DOUBLE]")
        self.result("uncertain")

    def test_saved_counts_and_spreads_cover_both_vectors(self):
        self.rows()
        for update in [
            {"count": [3]},
            {"count": [4, 4]},
            {"count": [True]},
            {"std": [0, 1]},
            {"std": [-1]},
            {"std": [float("nan")]},
            {"std": [float("inf")]},
            {"std": [True]},
            {"std": ["0"]},
            {"std": [None]},
            {"mean": [float("inf")]},
        ]:
            with self.subTest(update=update):
                self.stats["action"] = {"count": [4], "std": [0], **update}
                self.save()
                self.result("uncertain")
        del self.stats["action"]
        self.save()
        self.result("uncertain")
