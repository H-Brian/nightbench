from itertools import product
import json
from pathlib import Path
import unittest
from oracle import count


class Exposure(unittest.TestCase):
    def test_membership(self):
        for n in range(1, 9):
            for flags in product((0, 1), repeat=n):
                for w in range(1, n + 2):
                    got = count([flags], w)
                    pairs = [(i, j) for i in range(n) for j in range(i, min(i + w, n))]
                    truths = [(i, j) for i, j in pairs if flags[j]]
                    surprises = [(i, j) for i, j in truths if not flags[i]]
                    between = [(i, j) for i, j in surprises if not flags[min(i + w, n) - 1]]
                    clean = [(i, j) for i, j in pairs if not any(flags[i : i + w])]
                    self.assertEqual(got["valid_slots"], len(pairs))
                    self.assertEqual(got["padded_slots"], n * w - len(pairs))
                    self.assertEqual(got["human_slots"], len(truths))
                    self.assertEqual(got.get("policy_start_human_slots", 0), len(surprises))
                    self.assertEqual(
                        got["distinct_human_from_policy_starts"], len(set(j for i, j in surprises))
                    )
                    self.assertEqual(
                        got.get("both_ends_policy_with_help", 0), len(set(i for i, j in between))
                    )
                    self.assertEqual(
                        got.get("hidden_human_slots_between_unmarked_ends", 0), len(between)
                    )
                    self.assertEqual(got.get("unmarked_valid_slots", 0), len(clean))
                    self.assertEqual(
                        got["distinct_commands_in_unmarked_windows"], len(set(j for i, j in clean))
                    )

    def test_boundaries(self):
        c = count([[0, 0], [1, 1]], 100)
        self.assertEqual(c["mixed_starts"], 0)
        self.assertEqual(c["padded_slots"], 394)
        self.assertEqual(c["padding_with_human_tail_if_clamped"], 197)
        self.assertEqual(c["human_slots"], 3)

    def test_invalid(self):
        for x, w in [([[0, 2]], 1), ([[0, None]], 2), ([[]], 2), ([[0]], 0)]:
            with self.assertRaises(ValueError):
                count(x, w)

    def test_saved_totals(self):
        saved = json.loads(Path(__file__).with_name("oracle_counts.json").read_text())
        for k in ("rl", "hil"):
            for w, s in saved[k]["horizons"].items():
                self.assertEqual(s["valid_slots"] + s["padded_slots"], s["starts"] * int(w))
                self.assertEqual(s["distinct_human_commands"] + s["policy_starts"], s["starts"])
                self.assertEqual(
                    s["unmarked_starts"] + s["policy_starts_with_help"], s["policy_starts"]
                )
        rl = saved["rl"]["horizons"]["100"]
        self.assertEqual(rl["policy_starts_with_help"], 5 * 99)
        self.assertEqual(rl["policy_start_human_slots"], 5 * sum(range(100)))
        self.assertEqual(rl["human_slots"], 1098 * 100)
