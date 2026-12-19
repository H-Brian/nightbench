"""Offline registry tests. Everything lives inside a fresh temporary directory."""
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import registry


class RegistryTests(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name).resolve()
        self.folder = self.root / "registry"
        self.folder.mkdir()
        self.db = self.folder / "registry.sqlite3"
        self.file = self.root / "measure.csv"
        self.file.write_text("result\n0\n")
        self.record = dict(id="N1", claim="Observed a success", scope="One trial",
                           evidence_type="simulation", verdict="not observed",
                           observation="Zero hits", interpretation="Try more layouts",
                           caveat="One trial", checked="2026-12-19",
                           inputs=[dict(id="robot", ref="r1", url="https://example.org/r1")],
                           evidence=["measure.csv"], counts={"hits": 0})
        self.save(self.record)

    def save(self, *rows):
        (self.folder / "findings.json").write_text(json.dumps(rows))

    def call(self, *args):
        with redirect_stdout(io.StringIO()) as capture:
            rc = registry.main(args, self.folder)
        return rc, capture.getvalue()

    def test_index_and_stale_are_read_only(self):
        self.call("build")
        old = self.db.read_bytes()
        self.assertEqual(self.call("check")[0], 0)
        self.assertEqual(self.call("stale", "robot", "r1")[0], 0)
        self.assertEqual(self.call("stale", "robot", "r2")[0], 1)
        with self.assertRaises(ValueError):
            self.call("stale", "missing", "r1")
        self.assertEqual(old, self.db.read_bytes())
        self.assertIn("hits  0", self.call("show", "N1")[1])

    def test_append_and_history(self):
        self.call("build")
        newer = dict(self.record, id="N2", supersedes="N1",
                     inputs=[dict(self.record["inputs"][0], ref="r2")])
        self.save(self.record, newer)
        self.call("build")
        self.assertNotIn("N1", self.call("list")[1])
        self.assertIn("N1", self.call("list", "--all")[1])
        self.assertIn("N2", self.call("show", "N1")[1])
        self.assertIn("N1", self.call("show", "N2")[1])
        self.assertEqual(self.call("stale", "robot", "r2")[0], 0)
        self.save(self.record)
        with self.assertRaises(ValueError):
            self.call("build")

    def test_tampering_and_failed_updates(self):
        self.call("build")
        old = self.db.read_bytes()
        self.save(dict(self.record, claim="Changed"))
        with self.assertRaises(ValueError):
            self.call("check")
        with self.assertRaises(ValueError):
            self.call("build")
        self.save(self.record)
        self.file.write_text("changed")
        with self.assertRaises(ValueError):
            self.call("check")
        with self.assertRaises(ValueError):
            self.call("build")
        self.assertEqual(old, self.db.read_bytes())

    def test_invalid_input(self):
        for change in (dict(checked="2026-02-31"), dict(counts={"hits": -1}),
                       dict(evidence=["missing"]), dict(evidence=["../unsafe"]),
                       dict(inputs=[]), dict(supersedes="N1"), dict(unexpected="field")):
            self.save(dict(self.record, **change))
            with self.assertRaises(ValueError):
                self.call("build")
        self.save(self.record, self.record)
        with self.assertRaises(ValueError):
            self.call("build")
        self.save(dict(self.record, evidence=["measure.csv", "measure.csv"]))
        with self.assertRaises(sqlite3.IntegrityError):
            self.call("build")
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
