import json
from pathlib import Path
import random
import tempfile
import unittest
import pyarrow as pa
import pyarrow.parquet as pq
from check_commands import inspect, read

HERE = Path(__file__).resolve().parent


class TestRead(unittest.TestCase):
    def sample(self, marks, frames=(0, 1, 2)):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        d = Path(t.name)
        (d / "meta").mkdir()
        (d / "data").mkdir()
        (d / "meta/info.json").write_text(json.dumps({"total_frames": 3, "total_episodes": 1}))
        tab = pa.table({"episode_index": [0] * 3, "frame_index": frames, "flag": marks})
        pq.write_table(tab, d / "data" / "shard.parquet")
        return d

    def test_bad_input(self):
        for v in ([1, None, 0], [0.0, float("nan"), 0.0], [0, 2, 1]):
            with self.assertRaises(ValueError):
                read(self.sample(v), "flag", None)
        d = self.sample([0, 1, 0])
        with self.assertRaises(ValueError):
            read(d, "missing", None)
        for e in ([1], [], [0, 0]):
            with self.assertRaises(ValueError):
                read(d, "flag", e)
        with self.assertRaises(ValueError):
            read(self.sample([0, 0, 0], (0, 1, 1)), "flag", None)

    def test_multiple_shapes(self):
        self.assertEqual(read(self.sample([[0], [1], [0]]), "flag", [0]), {0: [0, 1, 0]})

    def test_disjoint(self):
        result = inspect({12: [0, 0, 0], 15: [1, 1, 0]}, 100)
        self.assertEqual(result["counts"]["policy_start_human_slots"], 0)

    def test_random(self):
        g = random.Random(21)
        for _ in range(250):
            n = g.randrange(1, 110)
            a = [g.randrange(2) for _ in range(n)]
            w = g.randrange(1, 160)
            s = inspect({6: a}, w)
            b = [a[i : i + w] for i in range(n)]
            r = s["counts"]
            self.assertEqual(sum(map(len, b)), r["valid_slots"])
            self.assertEqual(sum(sum(y) for y in b if not y[0]), r["policy_start_human_slots"])
            self.assertEqual(sum(not y[0] and any(y) for y in b), r["policy_starts_with_help"])
            self.assertEqual(
                sum(not y[0] and not y[-1] and any(y) for y in b), r["both_ends_policy_with_help"]
            )
            cover = set()
            for i, y in enumerate(b):
                if not any(y):
                    cover.update(range(i, i + len(y)))
            self.assertEqual(len(cover), r["distinct_commands_in_unmarked_windows"])

    def test_early_takeover(self):
        c = inspect({8: [0, 0, 1, 1, 0, 1]}, 3)["crossovers"][8]
        self.assertEqual(c["robot_starts_including_human"], [[0, 2], [4, 5]])

    def test_saved_census(self):
        a = json.loads((HERE / "results/loader.json").read_text())
        b = json.loads((HERE / "results/commands.json").read_text())["counts"]
        c = json.loads((HERE / "configuration/config_result.json").read_text())[
            "counts_if_each_start_used_once"
        ]
        self.assertEqual(a["human_slots"], b["human_slots"])
        self.assertEqual(a["human_slots"], c["marked_slots"])
        self.assertEqual(a["crossovers"], c["mixed_starts"])
        self.assertEqual(a["human_after_robot_start"], b["policy_start_human_slots"])
        self.assertEqual(a["valid_slots"] + a["pad"], 100 * a["starts"])
