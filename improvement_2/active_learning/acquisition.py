"""Acquisition functions for uncertainty-based active learning.

Research:
Enhancing DeepMetaIoT with Semantic Metadata Embeddings
and Uncertainty-Based Active Learning for IoT Sensor
Classification.

Portable adaptation of the historical research acquisition
implementation.

Random sampling provides the baseline acquisition strategy.
Least-confidence sampling ranks samples by their maximum
predicted class probability, with deterministic index-based
tie-breaking.
"""

import numpy as np


def _validate_indices(values, name):
    """Convert sample indices to a unique 1-D integer array."""

    indices = np.asarray(values, dtype=np.int64)

    if indices.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional."
        )

    if np.unique(indices).size != indices.size:
        raise ValueError(
            f"{name} contains duplicate indices."
        )

    return indices


def _validate_query_size(query_size, pool_size):
    """Validate the number of samples to acquire."""

    if (
        isinstance(query_size, (bool, np.bool_))
        or not isinstance(query_size, (int, np.integer))
    ):
        raise ValueError(
            "Query size must be an integer."
        )

    if not 0 <= query_size <= pool_size:
        raise ValueError("Invalid query size.")


def random_sampling(
    unlabeled_indices,
    query_size,
    seed=100,
):
    """Select random samples without replacement."""

    indices = _validate_indices(
        unlabeled_indices,
        "Unlabeled pool",
    )

    _validate_query_size(
        query_size,
        len(indices),
    )

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        indices,
        size=query_size,
        replace=False,
    )

    return np.sort(selected)


def least_confidence_sampling(
    unlabeled_indices,
    probabilities,
    query_size,
):
    """Select samples with the lowest maximum class probability.

    Each probability row must correspond to the sample at
    the same position in unlabeled_indices.

    Ties are resolved using the original sample index.
    Returned sample indices are sorted in ascending order.
    """

    indices = _validate_indices(
        unlabeled_indices,
        "Unlabeled pool",
    )

    probs = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probs.ndim != 2:
        raise ValueError(
            "Probabilities must be two-dimensional."
        )

    if probs.shape[1] == 0:
        raise ValueError(
            "At least one class is required."
        )

    if len(indices) != len(probs):
        raise ValueError(
            "Index/probability count mismatch."
        )

    _validate_query_size(
        query_size,
        len(indices),
    )

    if not np.isfinite(probs).all():
        raise ValueError(
            "Probabilities contain invalid values."
        )

    if (probs < 0).any() or (probs > 1).any():
        raise ValueError(
            "Probabilities outside [0, 1]."
        )

    if not np.allclose(
        probs.sum(axis=1),
        1.0,
        atol=1e-4,
    ):
        raise ValueError(
            "Probability rows must sum to 1."
        )

    confidence = np.max(
        probs,
        axis=1,
    )

    order = np.lexsort(
        (indices, confidence)
    )

    selected = indices[
        order[:query_size]
    ]

    return np.sort(selected)


def update_pools(
    labeled_indices,
    unlabeled_indices,
    selected,
):
    """Transfer acquired samples into the labeled pool."""

    labeled = _validate_indices(
        labeled_indices,
        "Labeled pool",
    )

    unlabeled = _validate_indices(
        unlabeled_indices,
        "Unlabeled pool",
    )

    acquired = _validate_indices(
        selected,
        "Selected samples",
    )

    if np.intersect1d(labeled, unlabeled).size:
        raise ValueError(
            "Labeled and unlabeled pools overlap."
        )

    if not np.isin(acquired, unlabeled).all():
        raise ValueError(
            "Selected samples must be unlabeled."
        )

    new_labeled = np.sort(
        np.concatenate([labeled, acquired])
    )

    new_unlabeled = np.setdiff1d(
        unlabeled,
        acquired,
    )

    return new_labeled, new_unlabeled
