"""Unit tests for portable dataset preprocessing."""

import unittest

import numpy as np
import pandas as pd

from preprocessing.dataset_loaders import (
    load_configuration,
    encode_labels,
    preprocess_dataframe,
    prepare_dataset,
    validate_preprocessing
)


class DatasetLoaderTests(unittest.TestCase):

    def setUp(self):
        self.spec = {
            "samples": 3,
            "time_steps": 2,
            "classes": 2,
            "metadata_column": "metadata",
            "excluded_columns": ["metadata", "label"],
            "missing_value_strategy":
                "replace_none_coerce_numeric_fillna",
            "mask_value": 1e-16,
            "label_mapping": {"A": 0, "B": 1}
        }

        self.df = pd.DataFrame({
            "metadata": ["sensor A", "sensor B", "sensor C"],
            "label": ["A", "B", "A"],
            "t0": [1.0, "None", 3.0],
            "t1": [np.nan, 2.0, 4.0]
        })

    def test_configuration(self):
        config = load_configuration()

        self.assertEqual(
            set(config["datasets"]),
            {"TS-N", "TS-M", "SensEUR"}
        )

    def test_label_mapping(self):
        y = encode_labels(
            ["B", "A", "B"],
            {"A": 0, "B": 1},
            2
        )

        np.testing.assert_array_equal(y, [1, 0, 1])

    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            encode_labels(
                ["A", "Unknown"],
                {"A": 0, "B": 1},
                2
            )

    def test_fractional_label(self):
        with self.assertRaises(ValueError):
            encode_labels([0, 1.5], None, 2)

    def test_missing_value_replacement(self):
        X, y, metadata = preprocess_dataframe(
            self.df,
            self.spec
        )

        self.assertEqual(X.shape, (3, 2, 1))
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.int64)

        self.assertEqual(
            X[0, 1, 0],
            np.float32(1e-16)
        )

        self.assertEqual(
            X[1, 0, 0],
            np.float32(1e-16)
        )

        self.assertEqual(metadata[1], "sensor B")

    def test_fillna_strategy(self):
        df = self.df.copy()
        df["t0"] = [1.0, np.nan, 3.0]

        spec = dict(
            self.spec,
            missing_value_strategy="fillna"
        )

        X, _, _ = preprocess_dataframe(df, spec)

        self.assertEqual(
            X[1, 0, 0],
            np.float32(1e-16)
        )

    def test_require_finite_strategy(self):
        df = self.df.copy()
        df["t0"] = [1.0, 2.0, 3.0]

        spec = dict(
            self.spec,
            missing_value_strategy="require_finite"
        )

        with self.assertRaises(ValueError):
            preprocess_dataframe(df, spec)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            preprocess_dataframe(
                self.df.drop(columns=["metadata"]),
                self.spec
            )

    def test_split_order_preserved(self):
        X, y, metadata = preprocess_dataframe(
            self.df,
            self.spec
        )

        result = prepare_dataset(
            X, y, metadata,
            np.array([2, 0]),
            np.array([1])
        )

        np.testing.assert_array_equal(
            result["X_train"],
            X[[2, 0]]
        )

        self.assertEqual(
            result["metadata_train"],
            ["sensor C", "sensor A"]
        )

    def test_split_overlap_rejected(self):
        X, y, metadata = preprocess_dataframe(
            self.df,
            self.spec
        )

        with self.assertRaises(ValueError):
            prepare_dataset(
                X, y, metadata,
                np.array([0, 1]),
                np.array([1, 2])
            )

    def test_incomplete_split_rejected(self):
        X, y, metadata = preprocess_dataframe(
            self.df,
            self.spec
        )

        with self.assertRaises(ValueError):
            prepare_dataset(
                X, y, metadata,
                np.array([0]),
                np.array([1])
            )

    def test_exact_validation(self):
        a = np.array([1, 2], dtype=np.float32)

        self.assertTrue(
            validate_preprocessing(a, a.copy())
        )

        self.assertFalse(
            validate_preprocessing(
                a,
                a.astype(np.float64)
            )
        )

        self.assertFalse(
            validate_preprocessing(
                a,
                np.array([1, 3], dtype=np.float32)
            )
        )


if __name__ == "__main__":
    unittest.main()
