"""Actual command shards with controlled readers, without video dependencies."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import duckdb
from nightbench.inspect_reader import check_reads, describe_reads


class ReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.key = "observation.images.wrist"
        self.info = {"features": {self.key: {"dtype": "video"}}}
        self.e = {
            "episode_index": 7,
            "length": 5,
            "dataset_from_index": 40,
            "data/chunk_index": 1,
            "data/file_index": 9,
            f"videos/{self.key}/chunk_index": 3,
            f"videos/{self.key}/file_index": 45,
            f"videos/{self.key}/from_timestamp": 3.0,
        }
        shard = self.root / "data/chunk-001/file-009.parquet"
        shard.parent.mkdir(parents=True)
        with duckdb.connect() as db:
            db.sql("""SELECT 40+j AS "index", 7 AS episode_index, j AS frame_index,
                (0.125*j)::DOUBLE AS "timestamp", (j<4)::INTEGER AS "observation.images.wrist_mask"
                FROM range(5) frames(j)""").write_parquet(str(shard))
        self.file = self.root / f"videos/{self.key}/chunk-003/file-045.mp4"
        self.file.parent.mkdir(parents=True)
        # Header stub only. No real decoder sees this fixture.
        self.file.write_bytes(b"\x00\x00\x00\x20ftyp")

    def run_reads(self, readers, ids=(7,), cams=("wrist",)):
        with patch(
            "nightbench.inspect_reader._readers", return_value=nullcontext(readers)
        ):
            return check_reads(
                self.root, self.info, [self.e], episode_ids=ids, cameras=cams
            )

    def test_offset_mask_and_exact_ranges(self):
        times = []

        def pyav(path, t):
            self.assertEqual(path, self.file)
            times.append(t)
            return "read" if t == 3 else "InvalidDataError"

        def codec(path, t):
            return "read" if t < 3.25 else "RuntimeError"

        row = self.run_reads({"pyav": pyav, "torchcodec": codec})
        d = row["details"]
        self.assertEqual(times, [3, 3.125, 3.25, 3.375, 3.5])
        self.assertEqual(row["status"], "review")
        self.assertEqual(
            (d["requested"], d["checked"], d["failed_all_available"], d["disagreed"]),
            (5, 5, 3, 1),
        )
        self.assertEqual(
            [(r["first"], r["last"], r["mask"]) for r in d["ranges"]],
            [(41, 41, 1), (42, 43, 1), (44, 44, 0)],
        )
        self.assertIn("rows 42–43", describe_reads(d)[1])
        self.assertNotIn(str(self.root), json.dumps(row, allow_nan=False))

    def test_missing_or_single_reader_is_uncertain(self):
        pyav = {"pyav": lambda *_: "read"}
        for readers in ({}, pyav, {**pyav, "torchcodec": lambda *_: "IndexError"}):
            self.assertEqual(self.run_reads(readers)["status"], "uncertain")
        both = {**pyav, "torchcodec": lambda *_: "read"}
        self.assertEqual(self.run_reads(both)["status"], "clear")
        self.file.write_bytes(b"#EXTM3U\n")
        report = self.run_reads(both)
        self.assertEqual(report["status"], "uncertain")
        self.assertEqual(report["details"]["checked"], 0)
        self.file.unlink()
        self.assertEqual(self.run_reads(both)["details"]["ranges"], [])

    def test_invalid_selection_paths_and_rows(self):
        for ids, cameras in [
            ([], None),
            ([7, 7], None),
            ([8], None),
            ([7], ["wrong"]),
            ([7], ["wrist", self.key]),
        ]:
            with self.assertRaises(ValueError):
                self.run_reads({}, ids, cameras)
        self.e["length"] = 10001
        with self.assertRaisesRegex(ValueError, "10,000"):
            self.run_reads({})
        self.e["length"] = 5
        self.e["dataset_from_index"] = 39
        with self.assertRaisesRegex(ValueError, "command IDs"):
            self.run_reads({})
        self.e["dataset_from_index"] = 40
        self.file.unlink()
        self.file.symlink_to(self.root.parent)
        with self.assertRaisesRegex(ValueError, "local file"):
            self.run_reads({})

    def test_targeted_cli_partial_download(self):
        import io
        from contextlib import redirect_stdout

        from nightbench.cli import main

        meta = self.root / "meta"
        (meta / "episodes").mkdir(parents=True)
        info = dict(
            self.info,
            codebase_version="v3.0",
            total_episodes=2,
            total_frames=45,
            fps=30,
        )
        (meta / "info.json").write_text(json.dumps(info))
        # Only episode 7 is available locally. The first data shard is absent.
        with duckdb.connect() as db:
            db.sql("""SELECT eid AS episode_index, n AS length, lo AS dataset_from_index,
                lo+n AS dataset_to_index, 1 AS "data/chunk_index", f AS "data/file_index",
                3 AS "videos/observation.images.wrist/chunk_index",
                45 AS "videos/observation.images.wrist/file_index",
                3::DOUBLE AS "videos/observation.images.wrist/from_timestamp",
                4::DOUBLE AS "videos/observation.images.wrist/to_timestamp"
                FROM (VALUES (0,40,0,8), (7,5,40,9)) AS clips(eid,n,lo,f)
            """).write_parquet(str(meta / "episodes/test.parquet"))
        readers = {"pyav": lambda *_: "read", "torchcodec": lambda *_: "IndexError"}
        out = io.StringIO()
        with (
            patch(
                "nightbench.inspect_reader._readers", return_value=nullcontext(readers)
            ),
            redirect_stdout(out),
        ):
            status = main(
                [
                    "inspect",
                    str(self.root),
                    "--verify-reads",
                    "7",
                    "--read-cameras",
                    "wrist",
                    "--format",
                    "json",
                    "--fail-on-review",
                ]
            )
        self.assertEqual(status, 1)
        (check,) = json.loads(out.getvalue())["checks"]
        self.assertEqual(check["id"], "camera_reads")
        self.assertEqual(check["details"]["disagreed"], 5)
