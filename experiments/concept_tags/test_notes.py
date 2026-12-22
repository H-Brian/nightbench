"""Offline regression checks. Requires numpy, scipy and scikit-learn. No input data."""

import json
import unittest
from pathlib import Path

import numpy as np
from collisions import audit
from cues import select
from evaluate import folds, rule
from review import budget_hits
from scipy import sparse
from triage import rank

HERE = Path(__file__).resolve().parent


class Cases(unittest.TestCase):
    def test_shared_tag_sets(self):
        rows = [dict(label=c, x=str(i), fold=i) for i, c in enumerate("yynny")]
        M = sparse.csr_matrix([[0, 1], [0, 1], [0, 1], [1, 1], [1, 1]])
        a = audit(rows, M)
        self.assertEqual(a["mixed_sets"], 2)
        self.assertEqual(a["least_mistakes_single_tagset_mapping"], 2)
        self.assertEqual(a["notes_in_mixed_sets"], 5)

    def test_ties(self):
        self.assertAlmostEqual(
            budget_hits(
                np.array([3, 1, 1, 1]), np.array([True, False, False, True]), 2
            ),
            1 + 1 / 3,
        )

    def test_cue_min_support(self):
        X = sparse.csr_matrix([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(select(X, np.array([1, 1, 0, 0]), 2), 0)
        self.assertIsNone(select(X, np.array([1, 1, 0, 0]), 3))

    def test_folds(self):
        rows = [
            dict(fold=k, domain=d)
            for k, d in [
                ("x", "realworld"),
                ("x", "realworld"),
                ("y", "realworld"),
                ("a", "sim"),
            ]
        ]
        folds0 = list(folds(rows))
        self.assertEqual(len(folds0), 2)
        self.assertEqual(list(folds0[0][1]), [2])
        self.assertEqual(list(folds0[0][2]), [0, 1])
        _, tr, te = next(folds(rows, True))
        self.assertEqual(list(tr), [0, 1, 2])
        self.assertEqual(list(te), [3])

    def test_review_is_blind(self):
        ref = [
            dict(text="red puck slipped", label="slip"),
            dict(text="target too far", label="reach"),
        ]
        new = [
            dict(id="a", text="puck slipped", label="a"),
            dict(id="b", text="balloon", label="b"),
        ]
        expected = rank(ref, new)
        self.assertTrue(expected[0]["no_shared_words"])
        self.assertIsNone(expected[0]["suggested"])
        self.assertEqual(expected[1]["suggested"], "slip")
        self.assertEqual(expected, rank(ref, [dict(x, label="secret") for x in new]))
        with self.assertRaises(ValueError):
            rank(ref, new * 2)

    def test_rule_priority(self):
        self.assertEqual(
            rule("records", "gripper closed at an odd angle"), "orientation deviation"
        )
        self.assertEqual(rule("records", "it slipped away"), "grasping error")

    def test_numbers(self):
        for name in ("records", "guardian", "vifailback"):
            data = json.loads((HERE / "results" / (name + ".json")).read_text())
            for d in data.values():
                for r in d["methods"].values():
                    m = np.array(r["matrix"])
                    self.assertEqual(m.trace(), r["correct"])
                    self.assertEqual(m.sum(), r["n"])
                    self.assertAlmostEqual(
                        np.mean(np.diag(m) / m.sum(1)), r["balanced"]
                    )
                    self.assertEqual(
                        sum(t["right"] for t in r["tasks"].values()), r["correct"]
                    )
                    self.assertEqual(sum(t["n"] for t in r["tasks"].values()), r["n"])
                for src in ("dense", "tfidf"):
                    joint = d["uce_vs_" + src]
                    self.assertEqual(sum(joint.values()), d["n"])
                    self.assertEqual(
                        joint["both"] + joint["only_other"],
                        d["methods"][src]["correct"],
                    )
                    self.assertEqual(
                        joint["both"] + joint["only_uce"],
                        d["methods"]["uce"]["correct"],
                    )

    def test_queue_matches(self):
        def read(name):
            return json.loads((HERE / "results" / (name + ".json")).read_text())

        for key, source, task in [
            ("real", "records", "masked"),
            ("second", "vifailback", "masked"),
            ("sim", "records", "sim_masked"),
        ]:
            a = read("queue")[key]
            for k, v in a["summary"].items():
                self.assertAlmostEqual(sum(x[k] for x in a["by_group"].values()), v)
            s = a["summary"]
            self.assertEqual(
                s["errors"],
                s["total"] - read(source)[task]["methods"]["tfidf"]["correct"],
            )
            if task == "masked":
                r = read("review")[source]["0.1"]
                self.assertEqual(r["slots"], s["inspect"])
                self.assertAlmostEqual(r["expected_found"]["margin"], s["caught"])


if __name__ == "__main__":
    unittest.main()
