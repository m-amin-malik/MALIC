"""Synthetic tests for portable evaluation utilities."""

import unittest

import numpy as np
import pandas as pd

from evaluation.evaluate import (
    classification_metrics,
    evaluate_probabilities
)

from evaluation.summarize_results import (
    summarize_history,
    compare_with_benchmarks
)


class EvaluationTests(unittest.TestCase):

    def test_perfect_classification(self):

        labels = np.array([0, 1, 2, 0, 1, 2])

        result = classification_metrics(
            labels, labels, 3
        )

        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_f1"], 1.0)
        self.assertAlmostEqual(result["weighted_f1"], 1.0)

    def test_probability_evaluation(self):

        labels = np.array([0, 1, 2])

        probabilities = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.8, 0.1]
        ])

        result = evaluate_probabilities(
            labels, probabilities, 3
        )

        self.assertAlmostEqual(
            result["accuracy"], 2 / 3
        )

        self.assertAlmostEqual(
            result["macro_f1"], 5 / 9
        )

    def test_invalid_probabilities(self):

        with self.assertRaises(ValueError):

            evaluate_probabilities(
                np.array([0]),
                np.array([[0.7, 0.7]]),
                2
            )

    def test_invalid_labels(self):

        with self.assertRaises(ValueError):

            classification_metrics(
                np.array([0, 3]),
                np.array([0, 1]),
                3
            )

    def test_missing_class_policy(self):

        labels = np.array([0, 1])

        result = classification_metrics(
            labels, labels, 3
        )

        self.assertAlmostEqual(
            result["macro_f1"], 2 / 3
        )

        self.assertAlmostEqual(
            result["weighted_f1"], 1.0
        )


class HistoricalSummaryTests(unittest.TestCase):

    def setUp(self):

        self.history = pd.DataFrame({
            "epoch": [1, 2, 3, 4, 5, 6],
            "val_accuracy": [.9, .8, .7, .6, .5, .4],
            "val_f1_score_macro": [.4, .5, .6, .7, .8, .9],
            "val_f1_score_avg": [.5, .6, .7, .8, .9, .4]
        })

    def test_baseline_independent_selection(self):

        result = summarize_history(
            self.history,
            "baseline_independent_top_k",
            top_k=2
        )

        metrics = result["metrics"]

        self.assertEqual(
            metrics["accuracy"]["selected_epochs"],
            [1, 2]
        )

        self.assertEqual(
            metrics["macro_f1"]["selected_epochs"],
            [5, 6]
        )

        self.assertEqual(
            metrics["weighted_f1"]["selected_epochs"],
            [4, 5]
        )

    def test_common_accuracy_selection(self):

        result = summarize_history(
            self.history,
            "accuracy_selected_top_k",
            top_k=2
        )

        for metric in result["metrics"].values():

            self.assertEqual(
                metric["selected_epochs"],
                [1, 2]
            )

        self.assertAlmostEqual(
            result["metrics"]["macro_f1"]["mean_percent"],
            45.0
        )

    def test_sample_standard_deviation(self):

        result = summarize_history(
            self.history,
            "baseline_independent_top_k",
            top_k=2
        )

        expected = np.std(
            [.9, .8], ddof=1
        ) * 100

        self.assertAlmostEqual(
            result["metrics"]["accuracy"]["std_percent"],
            expected
        )

    def test_tie_handling(self):

        frame = self.history.copy()

        frame.loc[2, "val_accuracy"] = .8

        result = summarize_history(
            frame,
            "accuracy_selected_top_k",
            top_k=2
        )

        accuracy = result["metrics"]["accuracy"]

        self.assertEqual(
            accuracy["selected_epochs"], [1, 2]
        )

        self.assertTrue(
            accuracy["ranking_cutoff_selection_ambiguous"]
        )

    def test_duplicate_mpnet_epoch(self):

        frame = pd.concat([
            self.history,
            pd.DataFrame({
                "epoch": [1],
                "val_accuracy": [.1],
                "val_f1_score_macro": [.1],
                "val_f1_score_avg": [.1]
            })
        ], ignore_index=True)

        result = summarize_history(
            frame,
            "accuracy_selected_top_k",
            top_k=2
        )

        self.assertEqual(
            result["metrics"]["accuracy"]["selected_epochs"],
            [2, 3]
        )

    def test_invalid_history(self):

        frame = self.history.copy()

        frame.loc[0, "val_accuracy"] = 90

        with self.assertRaises(ValueError):

            summarize_history(
                frame,
                "baseline_independent_top_k"
            )

    def test_primary_benchmark_comparison(self):

        result = compare_with_benchmarks(
            {
                "accuracy": 82.0,
                "macro_f1": 80.0,
                "weighted_f1": 81.0
            },
            {
                "accuracy": 85.0,
                "macro_f1": 86.0
            },
            {
                "accuracy": 79.0,
                "macro_f1": 78.0,
                "weighted_f1": 77.0
            }
        )

        metrics = result["metrics"]

        self.assertEqual(
            metrics["accuracy"]["difference_vs_paper_pp"],
            -3.0
        )

        self.assertEqual(
            metrics["accuracy"]["difference_vs_reproduction_pp"],
            3.0
        )

        self.assertIsNone(
            metrics["weighted_f1"]["difference_vs_paper_pp"]
        )


if __name__ == "__main__":
    unittest.main()
