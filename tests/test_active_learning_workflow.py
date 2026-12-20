"""Synthetic tests for portable active learning orchestration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from improvement_2.active_learning.protocols import (
    get_budget,
    get_protocol,
    get_random_round_seed,
)

from improvement_2.active_learning.workflow import (
    acquire_round,
    validate_pool,
    save_acquisition,
    evaluate_round_probabilities,
    fit_round,
)


class ProtocolTests(unittest.TestCase):

    def test_historical_budgets(self):

        expected = {
            "TS-N": [114, 228, 342, 456, 569],
            "TS-M": [238, 475, 712, 950, 1187],
            "SensEUR": [122, 244, 366, 488, 610],
        }

        for dataset, budgets in expected.items():

            actual = [
                get_budget(dataset, p)
                for p in (20, 40, 60, 80, 100)
            ]

            self.assertEqual(actual, budgets)

    def test_mpnet_sequential_initialization(self):

        for percentage, previous in (
            (40, 20),
            (60, 40),
            (80, 60),
            (100, 80),
        ):

            protocol = get_protocol(
                "TS-N",
                "mpnet",
                "least_confidence",
                percentage,
            )

            self.assertEqual(
                protocol["initialization"],
                "sequential_warm_start",
            )

            self.assertEqual(
                protocol["source_percentage"],
                previous,
            )

            self.assertTrue(protocol["retain_optimizer"])

    def test_senseur_frozen_initialization(self):

        for encoder in ("minilm", "mpnet"):

            protocol = get_protocol(
                "SensEUR",
                encoder,
                "least_confidence",
                80,
            )

            self.assertEqual(
                protocol["source_percentage"], 20
            )

            self.assertTrue(protocol["retain_optimizer"])

    def test_ts_m_fresh_optimizer(self):

        protocol = get_protocol(
            "TS-M", "minilm", "random", 40
        )

        self.assertFalse(protocol["retain_optimizer"])
        self.assertEqual(protocol["source_percentage"], 20)

    def test_fresh_initialization(self):

        protocol = get_protocol(
            "TS-N", "mpnet", "least_confidence", 20
        )

        self.assertEqual(protocol["initialization"], "fresh")
        self.assertIsNone(protocol["source_percentage"])

    def test_unsupported_combined_experiment(self):

        with self.assertRaises(ValueError):

            get_protocol(
                "TS-M", "mpnet", "least_confidence", 40
            )

    def test_random_seeds(self):

        self.assertEqual(
            [
                get_random_round_seed("TS-N", p)
                for p in (40, 60, 80)
            ],
            [101, 102, 103],
        )

    def test_historical_batch_policy(self):

        self.assertIsNone(
            get_protocol(
                "TS-N", "minilm", "random", 40
            )["batch_size"]
        )

        self.assertEqual(
            get_protocol(
                "TS-N", "mpnet", "least_confidence", 40
            )["batch_size"],
            32,
        )


class WorkflowTests(unittest.TestCase):

    def setUp(self):

        self.labeled = np.arange(114)
        self.unlabeled = np.arange(114, 569)
        self.validation = np.arange(569, 712)
        self.test = np.arange(712, 1018)
        self.universe = np.arange(1018)

    def acquire(self, strategy="random", **kwargs):

        return acquire_round(
            dataset="TS-N",
            strategy=strategy,
            target_percentage=40,
            labeled=self.labeled,
            unlabeled=self.unlabeled,
            validation=self.validation,
            test=self.test,
            universe=self.universe,
            **kwargs,
        )

    def test_random_acquisition(self):

        first = self.acquire()
        second = self.acquire()

        self.assertEqual(len(first["labeled"]), 228)
        self.assertEqual(len(first["selected"]), 114)
        self.assertEqual(first["random_seed"], 101)

        np.testing.assert_array_equal(
            first["selected"],
            second["selected"],
        )

    def test_least_confidence_acquisition(self):

        probabilities = np.zeros((455, 19))

        confidence = np.linspace(0.1, 0.99, 455)

        probabilities[:, 0] = confidence

        probabilities[:, 1:] = (
            (1 - confidence[:, None]) / 18
        )

        result = self.acquire(
            strategy="least_confidence",
            probabilities=probabilities,
            prediction_indices=self.unlabeled,
        )

        np.testing.assert_array_equal(
            result["selected"],
            self.unlabeled[:114],
        )

    def test_prediction_order_mismatch(self):

        with self.assertRaises(ValueError):

            self.acquire(
                strategy="least_confidence",
                probabilities=np.ones((455, 19)) / 19,
                prediction_indices=self.unlabeled[::-1],
            )

    def test_validation_leakage(self):

        invalid = self.validation.copy()
        invalid[0] = self.labeled[0]

        with self.assertRaises(ValueError):

            validate_pool(
                "TS-N",
                self.labeled,
                self.unlabeled,
                invalid,
                self.test,
                self.universe,
            )

    def test_full_budget(self):

        result = acquire_round(
            "TS-N",
            "least_confidence",
            100,
            np.arange(456),
            np.arange(456, 569),
            self.validation,
            self.test,
            self.universe,
        )

        self.assertEqual(len(result["labeled"]), 569)
        self.assertEqual(len(result["unlabeled"]), 0)

    def test_wrong_seed_rejected(self):

        with self.assertRaises(ValueError):
            self.acquire(random_seed=100)

    def test_acquisition_persistence(self):

        result = self.acquire()

        with tempfile.TemporaryDirectory() as directory:

            output = Path(directory) / "round_40"

            metadata = save_acquisition(result, output)

            self.assertEqual(
                metadata["labeled"]["count"], 228
            )

            np.testing.assert_array_equal(
                np.load(
                    output / "selected.npy",
                    allow_pickle=False,
                ),
                result["selected"],
            )

            with self.assertRaises(FileExistsError):
                save_acquisition(result, output)

    def test_probability_evaluation(self):

        labels = np.arange(19)

        probabilities = np.eye(19)

        result = evaluate_round_probabilities(
            labels,
            probabilities,
            "TS-N",
            "held_out_test",
        )

        self.assertEqual(
            result["evaluation_protocol"],
            "held_out_test",
        )

        self.assertTrue(result["metrics"])

    def test_training_requires_acknowledgement(self):

        with self.assertRaises(ValueError):

            fit_round(
                None, {}, None, None, None,
                None, None, None, None, None,
                None,
            )


if __name__ == "__main__":
    unittest.main()
