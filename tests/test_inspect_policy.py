"""Run the same local fixtures and policies as the user-facing CLI."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nightbench.cli import main
from nightbench.inspect_demo import example


def invoke(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        status = main(["inspect", *map(str, args)])
    return status, out.getvalue()


class InspectPolicy(unittest.TestCase):
    def test_fixture_outcomes(self):
        expected = {
            "baseline": {},
            "constant": {"constant_stats": "review"},
            "short-video": {"timing": "review", "split": "uncertain"},
            "duplicate": {"duplicates": "review", "split": "review"},
        }
        for case, alerts in expected.items():
            with self.subTest(case=case):
                status, output = invoke(
                    "--demo", "--case", case, "--format", "json",
                    "--require", "constant_stats", "timing", "duplicates", "split"
                )
                self.assertEqual(status, int(bool(alerts)))
                report = json.loads(output)
                self.assertTrue(report["synthetic"])
                self.assertEqual(report["case"], case)
                self.assertEqual(report["coverage"]["unmet"], alerts)
                self.assertEqual(report["counts"]["skipped"], 3)
                self.assertEqual(report["counts"]["clear"], 5 - len(alerts))

    def test_strict_and_selective_gates_compose(self):
        flags = ["--demo", "--case", "constant", "--require", "timing"]
        self.assertEqual(invoke(*flags)[0], 0)
        self.assertEqual(invoke(*flags, "--fail-on-review")[0], 1)

    def test_skipped_and_absent(self):
        status, output = invoke(
            "--demo", "--case", "baseline", "--require", "model", "camera_reads"
        )
        self.assertEqual(status, 1)
        self.assertIn("model (skipped)", output)
        self.assertIn("camera_reads (absent)", output)

    def test_local_input_and_invalid_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            example(Path(folder), "baseline")
            self.assertEqual(invoke(folder, "--require", "timing", "duplicates")[0], 0)
            self.assertEqual(invoke(folder, "--require", "split")[0], 1)
            for args in [
                (folder, "--case", "constant"),
                ("--demo", "--case", "wrong"),
                ("--demo", "--require", "typo"),
                ("--demo", "--require"),
            ]:
                with self.subTest(args=args), self.assertRaises(SystemExit) as raised:
                    invoke(*args)
                self.assertEqual(raised.exception.code, 2)

    def test_error_takes_precedence(self):
        report = {
            "counts": {"error": 1},
            "checks": [{"id": "timing", "status": "error"}],
        }
        with patch("nightbench.inspector.inspect_dataset", return_value=report):
            code, out = invoke(".", "--format", "json", "--require", "timing")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["coverage"]["unmet"], {"timing": "error"})
