"""Synthetic checks. Run from this directory with python -m unittest test_analysis."""

import unittest

import numpy as np

from analyze import analyze, index_block


MISS = "0" * 226
LIFT = "0" * 216 + "1" * 10
SHORT = "0" * 217 + "1" * 9
EARLY = "0" * 215 + "1" * 10 + "0"


def fixture(b):
    rng = np.random.default_rng(613000 + b)
    train = 710000 + 100 * b
    test = 810000 + 100 * b
    block = {
        "block": b, "teacher_ids": rng.choice(50, 6, replace=False).tolist(),
        "train": [], "test": [], "probe": [], "disagreement": list(range(18, 0, -1)),
        "placebo_seeds": rng.choice(range(train + 6, train + 18), 6, replace=False).tolist(),
    }

    def add(group, seed, switch, method, hits, selected=False):
        block[group].append(dict(seed=seed, switch=switch, method=method, hits=hits,
                                 selected=selected, pose=[float(seed), 0, 0, 1, 0, 0, 0]))

    for t in (136, 96):
        for i in range(18):
            add("train", train+i, t, "keep", LIFT if i in (0, 1) else MISS, i < 6)
            add("train", train+i, t, "sham", LIFT if i == 2 else MISS, i < 6)
        for i in range(32):
            add("test", test+i, t, "keep", LIFT if i == 0 and b % 2 == 0 else MISS)
            add("test", test+i, t, "mask", LIFT if i == 0 and b % 2 else MISS)
            add("test", test+i, t, "placebo", SHORT)
            add("test", test+i, t, "sham", EARLY)
    for i in range(8):
        add("probe", test+i, 136, "live", LIFT if i == 0 else MISS)
        add("probe", test+i, 136, "frozen", MISS)
    block["test"].reverse()
    return block


class Recount(unittest.TestCase):
    def test_score_and_resample(self):
        result = analyze(fixture(i) for i in reversed(range(16)))
        late = result["test"]["136"]
        for m in ("placebo", "sham"):
            self.assertEqual(late["sustained"]["methods"][m]["success"], 0)
            self.assertEqual(late["any"]["methods"][m]["success"], 512)
        self.assertEqual(late["sustained"]["contrasts"]["keep-mask"], {
            "n": 512, "wins": 8, "losses": 8, "both": 0, "neither": 496,
            "delta_pp": 0.0, "ci95_pp": [-1.5625, 1.5625],
        })
        audit = result["audit"]["96"]["sustained"]
        self.assertEqual((audit["rescues"], audit["reversals"]), (32, 16))
        self.assertEqual(audit["contrasts"]["keep-sham"]["n"], 96)
        probe = result["probe"]["sustained"]["contrasts"]["live-frozen"]
        self.assertEqual((probe["n"], probe["wins"], probe["ci95_pp"]), (128, 16, [12.5, 12.5]))

    def test_invalid_data(self):
        with self.assertRaisesRegex(ValueError, "one block"):
            analyze([fixture(0)] * 16)
        for pattern, edit in [
            ("duplicate", lambda d: d["probe"].append(d["probe"][0])),
            ("missing", lambda d: d["test"].pop()),
            ("pose", lambda d: d["probe"][0].update(pose=[0]*7)),
            ("hit string", lambda d: d["test"][0].update(hits="2"*226)),
            ("selection", lambda d: d["train"][0].update(selected=False)),
            ("ranking", lambda d: d["disagreement"].reverse()),
            ("placebo", lambda d: d["placebo_seeds"].clear()),
            ("diverged", lambda d: d["train"][0].update(hits="1"*226)),
        ]:
            with self.subTest(pattern=pattern):
                block = fixture(0)
                edit(block)
                with self.assertRaisesRegex(ValueError, pattern):
                    index_block(block)


if __name__ == "__main__":
    unittest.main()
