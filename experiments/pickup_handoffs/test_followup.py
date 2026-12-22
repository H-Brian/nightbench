"""Verify the saved rollouts of the two extensions with the public recount code."""

import json
from pathlib import Path
import unittest

from recount_extra import extra_scores
from recount_fresh import recount


class Extensions(unittest.TestCase):
    def test_extra(self):
        out = extra_scores(Path("out"), Path("extra"))
        self.assertEqual(out, json.loads(Path("extra-summary.json").read_text()))
        baseline = json.loads(Path("summary.json").read_text())
        for metric in ("sustained", "any"):
            self.assertEqual(
                out[metric]["methods"]["keep"],
                baseline["test"]["96"][metric]["methods"]["keep"],
            )

    def test_fresh(self):
        self.assertEqual(
            recount(Path("fresh")), json.loads(Path("fresh-summary.json").read_text())
        )

    def test_disjoint_inputs(self):
        def load(bucket, key):
            return [
                r
                for f in sorted(Path(bucket).glob("block-*.json"))
                for r in json.loads(f.read_text())[key]
            ]

        old = load("out", "test")
        new = load("fresh", "test")
        self.assertEqual(len(set(x["seed"] for x in old + new)), 1024)
        self.assertEqual(len(set(tuple(x["pose"]) for x in old + new)), 1024)
        train = load("out", "train") + load("fresh", "base")
        self.assertFalse(
            set(x["seed"] for x in train) & set(x["seed"] for x in old + new)
        )


if __name__ == "__main__":
    unittest.main()
