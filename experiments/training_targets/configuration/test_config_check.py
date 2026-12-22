from itertools import product
import json
import unittest

from config_check import HERE, exposure, read_config


class ConfigCheck(unittest.TestCase):
    def test_all_short_sequences(self):
        for n in range(1, 9):
            for bits in product([0, 1], repeat=n):
                for width in range(1, n + 2):
                    chunks = [bits[i : i + width] for i in range(n)]
                    totals = exposure(bits, width)
                    self.assertEqual(totals["valid_slots"], sum(map(len, chunks)))
                    self.assertEqual(totals["padding"], sum(width - len(c) for c in chunks))
                    self.assertEqual(totals["marked_slots"], sum(sum(c) for c in chunks))
                    self.assertEqual(
                        totals["marked_slots_after_unmarked_start"],
                        sum(sum(c) for c in chunks if not c[0]),
                    )
                    self.assertEqual(totals["mixed_starts"], sum(len(set(c)) > 1 for c in chunks))
                    self.assertEqual(totals["only_human_starts"], sum(all(c) for c in chunks))

    def test_refuse_incomplete(self):
        for bits in ([], [0, None], [1, 2]):
            with self.assertRaises(ValueError):
                exposure(bits, 5)
        with self.assertRaises(ValueError):
            read_config(b"{}")

    def test_saved_results(self):
        audit = json.loads((HERE / "config_result.json").read_text())
        self.assertEqual(sorted(audit["marked_episodes"]), ["34", "38", "39", "41", "43"])
        totals = audit["counts_if_each_start_used_once"]
        self.assertEqual(totals["valid_slots"] + totals["padding"], totals["starts"] * 100)
        self.assertEqual(totals["mixed_starts"], 495)
        self.assertEqual(totals["marked_slots"], 109800)
        self.assertEqual(totals["marked_slots_after_unmarked_start"], 24750)


if __name__ == "__main__":
    unittest.main()
