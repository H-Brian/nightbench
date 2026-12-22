"""Small unit tests independent of the model weights and source data."""

import unittest

import numpy as np

from score_images import (
    collision_summary,
    contrast,
    metrics,
    tag_rates,
    to_sparse_matrix,
)


class VisionTests(unittest.TestCase):
    def test_held_out_not_used_for_centroids(self):
        x = np.array([[1, 0], [0, 1], [2, 0], [0, 3], [0, 0]])
        y = np.array([0, 1, 1, 0, 1])
        ref = np.array([True, True, False, False, False])
        s = contrast(x, y, ref, ~ref)
        self.assertEqual(s.tolist(), [-1, 1, 0])
        y[~ref] = 1 - y[~ref]
        self.assertEqual(s.tolist(), contrast(x, y, ref, ~ref).tolist())

    def test_collisions_use_all_binary_entries(self):
        x = np.array([[0, 1], [1, 0], [0, 1], [0, 1], [1, 0]])
        y = np.array([0, 0, 1, 1, 0])
        self.assertEqual(
            collision_summary(x, y),
            {
                "unique_binary_vectors": 2,
                "vectors_with_both_outcomes": 1,
                "episodes_with_both_outcomes": 3,
                "minimum_misses_using_binary_only": 1,
            },
        )

    def test_misses_and_auc(self):
        z = metrics([-1, 0, 0.5, 0], [1, 1, 0, 0])
        self.assertEqual(
            z,
            {
                "correct": 0,
                "false_success": 1,
                "false_failure": 1,
                "tied": 2,
                "pairwise_auc": 0.125,
            },
        )

    def test_shared_coordinates(self):
        compressed, keys = to_sparse_matrix(
            np.array([[7, 5], [5, 4]]), np.array([[1, 0], [1, 1]])
        )
        self.assertEqual(keys.tolist(), [4, 5, 7])
        self.assertEqual(compressed.tolist(), [[0, 0, 1], [1, 1, 0]])

    def test_tag_subset(self):
        ids = np.array([[42289], [10520], [42289]])
        toy = np.array([[10520]])
        result = tag_rates(
            ids,
            np.ones_like(ids, bool),
            toy,
            np.zeros_like(toy, bool),
            np.array([True, True, False]),
            np.array([False, True, True]),
        )
        self.assertEqual(
            result["42289"], {"success_21": 0, "failure_23": 1, "toy_8": 0}
        )
        self.assertEqual(
            result["42289_10520"], {"success_21": 1, "failure_23": 1, "toy_8": 0}
        )


if __name__ == "__main__":
    unittest.main()
