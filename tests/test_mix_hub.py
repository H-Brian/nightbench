import fnmatch
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nightbench.mix_hub import resolve


class TestHubInputs(unittest.TestCase):
    pin = "a10d" * 10
    url = f"hf://datasets/example-user/robot_data.v3@{pin}"

    def test_local_needs_no_hub(self):
        with patch.dict(sys.modules, huggingface_hub=None):
            self.assertEqual(resolve("clips"), (Path("clips"), None))
            with self.assertRaisesRegex(ValueError, r"\[hub\]"):
                resolve(self.url)

    def test_download_is_anonymous_and_scoped(self):
        fetch = Mock(return_value="cache")
        with patch.dict(
            sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=fetch)
        ):
            self.assertEqual(resolve(self.url), (Path("cache"), self.url))
        fetch.assert_called_once()
        args = fetch.call_args.kwargs
        self.assertEqual(args["repo_id"], "example-user/robot_data.v3")
        self.assertEqual(args["repo_type"], "dataset")
        self.assertEqual(args["revision"], self.pin)
        self.assertIs(args["token"], False)
        for name, allowed in [
            ("meta/info.json", True),
            ("meta/tasks.jsonl", True),
            ("data/0.parquet", True),
            ("data/chunk-000/0.parquet", True),
            ("meta/episodes/0.parquet", True),
            ("meta/episodes/chunk-000/0.parquet", True),
            ("videos/front/file.mp4", False),
            ("data/task.py", False),
            ("example.parquet", False),
        ]:
            with self.subTest(name=name):
                self.assertEqual(
                    any(fnmatch.fnmatchcase(name, p) for p in args["allow_patterns"]),
                    allowed,
                )

    def test_rejects_unpinned_and_invalid_inputs_before_download(self):
        fetch = Mock()
        with patch.dict(
            sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=fetch)
        ):
            for spec in [
                "",
                "hf://datasets/team/demo",
                "hf://datasets/team/demo@main",
                self.url[:-1],
                self.url[:-1] + "g",
                self.url + "/extra",
                self.url + "?token=test",
                self.url.replace("example-user", ".."),
                self.url.replace("robot_data", "bad--id"),
                self.url.replace("datasets", "models"),
                "https://example.org",
            ]:
                with self.subTest(spec=spec), self.assertRaises(ValueError):
                    resolve(spec)
        fetch.assert_not_called()

    def test_errors_omit_private_details(self):
        fetch = Mock(side_effect=OSError("private cache path"))
        with (
            patch.dict(
                sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=fetch)
            ),
            self.assertRaisesRegex(ValueError, "public access") as caught,
        ):
            resolve(self.url)
        self.assertNotIn("private cache", str(caught.exception))
