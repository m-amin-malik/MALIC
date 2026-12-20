"""Dataset-specific preprocessing for DeepMetaIoT experiments.

Preserves historical feature transformations, label IDs and row order.
Raw datasets and historical split indices are supplied by the caller.
No data downloads, model loading or training are performed.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "dataset_preprocessing.json"
)


def load_configuration(config_path=None):
    path = (
        Path(config_path)
        if config_path is not None
        else DEFAULT_CONFIG
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def encode_labels(labels, mapping, num_classes):
    """Preserve historical label IDs without fitting a new encoder."""

    labels = pd.Series(labels)

    if mapping is not None:
        labels = labels.map(mapping)

    numeric = pd.to_numeric(labels, errors="raise")

    values = numeric.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite class labels.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Non-integer class labels.")

    if np.any(values < 0) or np.any(values >= num_classes):
        raise ValueError("Class labels outside the expected range.")

    result = values.astype(np.int64)

    if not np.array_equal(
        np.unique(result),
        np.arange(num_classes)
    ):
        raise ValueError("Unexpected dataset class coverage.")

    return result


def preprocess_dataframe(df, spec):
    """Convert a raw dataset into features, labels and metadata."""

    if len(df) != spec["samples"]:
        raise ValueError("Unexpected number of dataset samples.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate dataset columns.")

    required = set(spec["excluded_columns"])

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    features = df.drop(
        columns=spec["excluded_columns"]
    )

    strategy = spec["missing_value_strategy"]

    if strategy == "replace_none_coerce_numeric_fillna":
        features = features.replace(
            "None",
            spec["mask_value"],
            regex=True
        )

        features = features.apply(
            pd.to_numeric,
            errors="coerce"
        )

        features = features.fillna(
            spec["mask_value"]
        )

    elif strategy == "fillna":
        features = features.fillna(
            spec["mask_value"]
        )

    elif strategy != "require_finite":
        raise ValueError("Unknown missing-value strategy.")

    X = features.to_numpy(dtype=np.float32)

    expected_shape = (
        spec["samples"],
        spec["time_steps"]
    )

    if X.shape != expected_shape:
        raise ValueError(
            f"Unexpected feature shape: {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError("Non-finite time-series values.")

    X = X.reshape(
        spec["samples"],
        spec["time_steps"],
        1
    )

    y = encode_labels(
        df["label"],
        spec["label_mapping"],
        spec["classes"]
    )

    metadata = df[
        spec["metadata_column"]
    ].astype(str).tolist()

    return X, y, metadata


def load_dataset(
    dataset,
    raw_path,
    config_path=None,
    metadata_protocol="baseline"
):
    """Load a dataset while preserving its historical row order.

    TS-N historically used latin-1 for baseline preprocessing
    and the default UTF-8 CSV reader for standalone MPNet metadata.
    The metadata protocol explicitly preserves that distinction.
    """

    config = load_configuration(config_path)

    if dataset not in config["datasets"]:
        raise ValueError(f"Unknown dataset: {dataset}")

    if metadata_protocol not in ("baseline", "mpnet"):
        raise ValueError("Unknown metadata protocol.")

    spec = config["datasets"][dataset]

    if spec["format"] == "csv":
        df = pd.read_csv(
            raw_path,
            encoding=spec["encoding"]
        )
    elif spec["format"] == "excel":
        df = pd.read_excel(raw_path)
    else:
        raise ValueError("Unsupported dataset format.")

    X, y, metadata = preprocess_dataframe(df, spec)

    if (
        dataset == "TS-N"
        and metadata_protocol == "mpnet"
    ):
        metadata_df = pd.read_csv(
            raw_path,
            encoding=spec["mpnet_csv_encoding"]
        )

        if len(metadata_df) != len(df):
            raise ValueError("Metadata row count differs.")

        if not metadata_df["label"].equals(df["label"]):
            raise ValueError("Metadata label order differs.")

        metadata = metadata_df[
            spec["metadata_column"]
        ].astype(str).tolist()

    return X, y, metadata


def load_ts_n(raw_path, config_path=None, metadata_protocol="baseline"):
    return load_dataset(
        "TS-N", raw_path, config_path, metadata_protocol
    )


def load_ts_m(raw_path, config_path=None, metadata_protocol="baseline"):
    return load_dataset(
        "TS-M", raw_path, config_path, metadata_protocol
    )


def load_senseur(raw_path, config_path=None, metadata_protocol="baseline"):
    return load_dataset(
        "SensEUR", raw_path, config_path, metadata_protocol
    )


def prepare_dataset(
    X,
    y,
    metadata,
    train_indices,
    test_indices
):
    """Apply caller-supplied historical indices without reordering."""

    if len(X) != len(y) or len(X) != len(metadata):
        raise ValueError("Dataset components are not aligned.")

    train = np.asarray(train_indices)
    test = np.asarray(test_indices)

    for indices in (train, test):

        if indices.ndim != 1:
            raise ValueError("Indices must be one-dimensional.")

        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Indices must be integers.")

        if len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate split indices.")

        if np.any(indices < 0) or np.any(indices >= len(X)):
            raise ValueError("Split indices out of bounds.")

    if np.intersect1d(train, test).size:
        raise ValueError("Training and testing splits overlap.")

    if not np.array_equal(
        np.sort(np.concatenate([train, test])),
        np.arange(len(X))
    ):
        raise ValueError("Split coverage is incomplete.")

    return {
        "X_train": X[train],
        "X_test": X[test],
        "y_train": y[train],
        "y_test": y[test],
        "metadata_train": [metadata[i] for i in train],
        "metadata_test": [metadata[i] for i in test]
    }


def validate_preprocessing(actual, reference):
    """Require exact shape, dtype and numerical equality."""

    return bool(
        actual.shape == reference.shape
        and actual.dtype == reference.dtype
        and np.array_equal(actual, reference)
    )
