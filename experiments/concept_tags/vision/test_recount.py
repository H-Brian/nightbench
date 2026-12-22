"""Verify aggregate counts without model dependencies."""
import copy
import json
import unittest
from pathlib import Path

import offline_check


class RecountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent
        cls.data = json.loads((root / "image_results.json").read_text())
        cls.high = json.loads((root / "sensitivity.json").read_text())

    def test_saved_recount(self):
        self.assertTrue(offline_check.recount(self.data))
        self.assertTrue(offline_check.sensitivity_recount(self.data, self.high))

    def test_edited_count_is_rejected(self):
        data = copy.deepcopy(self.data)
        data["views"]["end"]["performance"]["uce_binary"]["correct"] += 1
        with self.assertRaises(AssertionError):
            offline_check.recount(data)

    def test_edited_tag_order_is_rejected(self):
        data = copy.deepcopy(self.data)
        row = next(r for r in data["views"]["end"]["held_out"] if r["episode"] == 58)
        row["active_ids"].reverse()
        with self.assertRaises(AssertionError):
            offline_check.recount(data)

    def test_selected_rows_are_fixed(self):
        high = copy.deepcopy(self.high)
        del high["active_ids_280_by_episode"]["58"]
        with self.assertRaises(AssertionError):
            offline_check.sensitivity_recount(self.data, high)


if __name__ == "__main__":
    unittest.main()
