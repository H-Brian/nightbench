"""Small local v3 fixtures for the packaged entry point, no network or model."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from nightbench.cli import main
from nightbench.inspector import inspect_dataset, describe
from nightbench.inspect_demo import example


def invoke(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(["inspect", *map(str, args)])
    return code, out.getvalue(), err.getvalue()


def checks(report):
    return {r["id"]: r for r in report["checks"]}


def contents(path):
    return {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }


class InspectCommand(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        example(self.root)
        self.meta = self.root / "meta"
        self.info = self.meta / "info.json"
        self.split = self.root / "split.json"

    def test_targeted_reads_do_not_silently_replace_other_checks(self):
        for flags in (
            ("--read-cameras", "wrist"),
            ("--video", "--verify-reads", "0"),
            ("--model", "example", "--verify-reads", "0"),
        ):
            with self.subTest(flags), self.assertRaises(SystemExit) as raised:
                invoke(self.root, *flags)
            self.assertEqual(raised.exception.code, 2)

    def test_read_only_and_explanations(self):
        before = contents(self.root)
        result = inspect_dataset(self.root, split=self.split)
        self.assertEqual(contents(self.root), before)
        rows = checks(result)
        self.assertEqual(len(rows), 8)
        self.assertEqual(
            rows["timing"]["details"]["episodes_by_reason"]["neighbor_at_risk"], 1
        )
        self.assertEqual(rows["duplicates"]["details"]["extra_copies"], 1)
        self.assertEqual(rows["split"]["details"]["examples"], [1])
        self.assertEqual(rows["constant_stats"]["details"]["flagged_channels"], 1)
        self.assertEqual(rows["camera_order"]["status"], "skipped")
        self.assertIn("Episode 0", describe(result))
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertIn("cannot prove", describe(result))

    def test_demo_ci(self):
        status, output, error = invoke("--demo", "--format", "json", "--fail-on-review")
        self.assertEqual((status, error), (1, ""))
        doc = json.loads(output)
        self.assertTrue(doc["synthetic"])
        self.assertEqual(doc["counts"]["review"], 4)
        status, text, err = invoke(self.root)
        self.assertEqual((status, err), (0, ""))
        self.assertIn("Nightbench Inspect", text)

    def test_malformed_split(self):
        self.split.write_text('{"train":[0],"evaluation":[44]}')
        code, out, err = invoke(self.root, "--split", self.split)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("Unknown episode", err)

    def test_short_span_prevents_clear_split_between_different_movements(self):
        import duckdb

        data = self.root / "data/demo.parquet"
        with duckdb.connect() as db:
            db.sql("""SELECT i AS episode_index, j AS frame_index,
            [j::FLOAT, 1::FLOAT] AS "observation.state", [(j+i)::FLOAT] AS action
            FROM range(2) AS ep(i) CROSS JOIN range(40) AS frame(j)""").write_parquet(
                str(data)
            )
        r = checks(inspect_dataset(self.root, split=self.split))
        self.assertEqual(r["duplicates"]["status"], "clear")
        self.assertEqual(r["split"]["status"], "uncertain")
        self.assertTrue(r["split"]["details"]["short_spans"])

    def test_strict_skipped_video(self):
        from unittest.mock import patch

        sample = {
            "checks": [{"id": "repeated_frames", "status": "skipped"}],
            "counts": {"review": 0, "uncertain": 0, "skipped": 1, "error": 0},
        }
        with patch("nightbench.inspector.inspect_dataset", return_value=sample):
            self.assertEqual(
                invoke(self.root, "--format", "json", "--fail-on-review")[0], 0
            )
            self.assertEqual(
                invoke(self.root, "--video", "--format", "json", "--fail-on-review")[0],
                1,
            )

    def test_reused_row_range(self):
        import duckdb

        metadata = self.meta / "episodes/demo.parquet"
        with duckdb.connect() as db:
            db.read_parquet(str(metadata)).select(
                "* REPLACE (0 AS dataset_from_index, 40 AS dataset_to_index)"
            ).write_parquet(str(metadata.with_name("changed.parquet")))
        metadata.unlink()
        code, _, err = invoke(self.root, "--split", self.split)
        self.assertEqual(code, 2)
        self.assertIn("row ranges", err)

    def test_missing_stats(self):
        (self.meta / "stats.json").unlink()
        r = checks(inspect_dataset(self.root))
        self.assertEqual(r["constant_stats"]["status"], "skipped")
        self.assertEqual(r["timing"]["status"], "review")

    def test_metadata_only(self):
        (self.root / "data/demo.parquet").unlink()
        r = checks(inspect_dataset(self.root, split=self.split))
        self.assertEqual(r["split"]["status"], "uncertain")
        self.assertEqual(r["duplicates"]["status"], "skipped")
        self.assertEqual(r["timing"]["status"], "review")

    def test_trajectory_only(self):
        (self.meta / "episodes/demo.parquet").unlink()
        r = checks(inspect_dataset(self.root))
        self.assertEqual(r["overlap"]["status"], "skipped")
        self.assertEqual(r["timing"]["status"], "skipped")
        self.assertEqual(r["constant_stats"]["status"], "review")

    def test_bad_counts(self):
        d = json.loads(self.info.read_text())
        d["total_episodes"] = 3
        self.info.write_text(json.dumps(d))
        self.assertEqual(invoke(self.root)[0], 2)

    def test_bad_metadata(self):
        d = json.loads(self.info.read_text())
        d["features"]["observation.images.front"]["info"] = {"video.fps": 15}
        self.info.write_text(json.dumps(d))
        self.assertEqual(invoke(self.root)[0], 2)
        d["codebase_version"] = "v2.1"
        self.info.write_text(json.dumps(d))
        self.assertEqual(invoke(self.root)[0], 2)

    def test_video_arguments(self):
        self.assertEqual(invoke(self.root, "--video", "--sample", "0")[0], 2)
        self.assertEqual(
            invoke(self.root, "--video", "--views", "wrist", "wrist")[0], 2
        )
        self.assertEqual(
            invoke(self.root, "--video", "--views", "wrist", "front")[0], 2
        )
        with self.assertRaises(SystemExit):
            invoke(self.root, "--sample", "4")

    def test_model_name_mismatch(self):
        a, b, c = ("observation.images." + k for k in ("front", "camera1", "camera3"))
        cfg = self.root / "config.json"
        cfg.write_text(
            json.dumps(
                {"input_features": {b: {"type": "VISUAL"}, c: {"type": "VISUAL"}}}
            )
        )
        prep = self.root / "policy_preprocessor.json"
        prep.write_text(json.dumps({"steps": [{"config": {"rename_map": {a: b}}}]}))
        res = checks(inspect_dataset(self.root, model=self.root))["model"]
        self.assertEqual(res["status"], "review")
        self.assertEqual(res["details"]["unmatched_inputs"], [c])
        cfg.write_text(json.dumps({"input_features": {b: {"type": "VISUAL"}}}))
        self.assertEqual(
            checks(inspect_dataset(self.root, model=self.root))["model"]["status"],
            "clear",
        )
        prep.write_text('{"steps":[{"config":{"rename_map":[]}}]}')
        self.assertEqual(invoke(self.root, "--model", self.root)[0], 2)

    def test_bad_timing_no_traceback(self):
        self.info.write_text("null")
        self.assertEqual(invoke(self.root)[0], 2)
