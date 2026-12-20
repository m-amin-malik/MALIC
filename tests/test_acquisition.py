"""Synthetic unit tests for active learning acquisition.

Run from the repository root:

    python -m unittest discover -s tests -v
"""

import unittest
import numpy as np

from improvement_2.active_learning.acquisition import (
    random_sampling,
    least_confidence_sampling,
    update_pools,
)


class AcquisitionTests(unittest.TestCase):

    def test_random_reproducibility(self):

        indices = np.arange(100)

        first = random_sampling(
            indices, 20, seed=100
        )

        second = random_sampling(
            indices, 20, seed=100
        )

        np.testing.assert_array_equal(
            first, second
        )

        self.assertEqual(
            len(np.unique(first)), 20
        )


    def test_least_confidence(self):

        selected = least_confidence_sampling(
            [40, 10, 30, 20],
            [
                [0.9, 0.1],
                [0.55, 0.45],
                [0.55, 0.45],
                [0.7, 0.3],
            ],
            2,
        )

        np.testing.assert_array_equal(
            selected, [10, 30]
        )


    def test_tie_breaking(self):

        selected = least_confidence_sampling(
            [9, 3, 7, 1, 5],
            np.full((5, 2), 0.5),
            3,
        )

        np.testing.assert_array_equal(
            selected, [1, 3, 5]
        )


    def test_pool_update(self):

        labeled, unlabeled = update_pools(
            [10, 20],
            [30, 40, 50, 60],
            [50, 30],
        )

        np.testing.assert_array_equal(
            labeled, [10, 20, 30, 50]
        )

        np.testing.assert_array_equal(
            unlabeled, [40, 60]
        )


    def test_invalid_probabilities(self):

        with self.assertRaises(ValueError):

            least_confidence_sampling(
                [1],
                [[0.2, 0.3]],
                1,
            )


    def test_duplicate_indices(self):

        with self.assertRaises(ValueError):

            random_sampling(
                [1, 1, 2],
                1,
            )


    def test_invalid_query_size(self):

        with self.assertRaises(ValueError):

            random_sampling(
                [1, 2],
                3,
            )


    def test_pool_overlap(self):

        with self.assertRaises(ValueError):

            update_pools(
                [1, 2],
                [2, 3],
                [3],
            )


    def test_zero_budget(self):

        selected = random_sampling(
            [1, 2, 3],
            0,
        )

        self.assertEqual(
            len(selected), 0
        )


    def test_full_budget(self):

        selected = random_sampling(
            [3, 1, 2],
            3,
        )

        np.testing.assert_array_equal(
            selected, [1, 2, 3]
        )


if __name__ == "__main__":

    unittest.main()
