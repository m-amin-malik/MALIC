"""Portable active learning orchestration.

All real training and prediction operations require explicit calls.
Importing this module does not train or load a model.
"""

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

from .acquisition import (
    random_sampling,
    least_confidence_sampling,
    update_pools,
)

from .protocols import (
    PERCENTAGES,
    get_budget,
    get_protocol,
    get_random_round_seed,
    load_active_configuration,
)


def _indices(values, name):

    values = np.asarray(values)

    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if values.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers.")

    values = values.astype(np.int64, copy=False)

    if np.any(values < 0):
        raise ValueError(f"{name} contains negative indices.")

    if len(np.unique(values)) != len(values):
        raise ValueError(f"{name} contains duplicates.")

    return values


def _array_hash(values):

    values = np.ascontiguousarray(values)

    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(str(values.shape).encode())
    digest.update(values.tobytes())

    return digest.hexdigest()


def validate_pool(
    dataset,
    labeled,
    unlabeled,
    validation,
    test,
    universe,
):

    labeled = _indices(labeled, "labeled")
    unlabeled = _indices(unlabeled, "unlabeled")
    validation = _indices(validation, "validation")
    test = _indices(test, "test")
    universe = _indices(universe, "universe")

    groups = [
        labeled,
        unlabeled,
        validation,
        test,
    ]

    combined = np.concatenate(groups)

    if len(np.unique(combined)) != len(combined):
        raise ValueError("Dataset partitions overlap.")

    if not np.array_equal(
        np.sort(combined),
        np.sort(universe),
    ):
        raise ValueError(
            "Partitions do not cover the supplied universe."
        )

    config = load_active_configuration()

    expected_pool_size = config[
        "datasets"
    ][dataset]["pool_size"]

    if len(labeled) + len(unlabeled) != expected_pool_size:
        raise ValueError("Unexpected acquisition pool size.")

    if not len(validation) or not len(test):
        raise ValueError(
            "Validation and test partitions must be nonempty."
        )

    return labeled, unlabeled, validation, test


def acquire_round(
    dataset,
    strategy,
    target_percentage,
    labeled,
    unlabeled,
    validation,
    test,
    universe,
    probabilities=None,
    prediction_indices=None,
    random_seed=None,
):

    """Perform one acquisition round without accessing labels."""

    if strategy not in ("random", "least_confidence"):
        raise ValueError("Unsupported acquisition strategy.")

    if target_percentage not in PERCENTAGES[1:]:
        raise ValueError("Invalid target percentage.")

    labeled, unlabeled, validation, test = validate_pool(
        dataset,
        labeled,
        unlabeled,
        validation,
        test,
        universe,
    )

    previous_percentage = PERCENTAGES[
        PERCENTAGES.index(target_percentage) - 1
    ]

    if len(labeled) != get_budget(
        dataset, previous_percentage
    ):
        raise ValueError("Incorrect previous labeling budget.")

    target = get_budget(dataset, target_percentage)
    query_size = target - len(labeled)

    seed_used = None

    if query_size == len(unlabeled):

        # At 100%, every remaining sample is acquired.
        selected = np.sort(unlabeled.copy())

    elif strategy == "random":

        historical_seed = get_random_round_seed(
            dataset, target_percentage
        )

        if random_seed is None:
            random_seed = historical_seed

        if random_seed is None:
            raise ValueError(
                "An explicitly verified random seed is required."
            )

        if (
            historical_seed is not None
            and random_seed != historical_seed
        ):
            raise ValueError(
                "Random seed differs from historical protocol."
            )

        seed_used = int(random_seed)

        selected = random_sampling(
            unlabeled,
            query_size,
            seed=seed_used,
        )

    else:

        if probabilities is None or prediction_indices is None:
            raise ValueError(
                "Aligned unlabeled predictions are required."
            )

        prediction_indices = _indices(
            prediction_indices,
            "prediction_indices",
        )

        if not np.array_equal(
            prediction_indices,
            unlabeled,
        ):
            raise ValueError(
                "Prediction indices do not match pool ordering."
            )

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64,
        )

        classes = load_active_configuration()[
            "datasets"
        ][dataset]["classes"]

        if probabilities.shape != (
            len(unlabeled),
            classes,
        ):
            raise ValueError(
                "Unexpected prediction probability shape."
            )

        selected = least_confidence_sampling(
            unlabeled,
            probabilities,
            query_size,
        )

    new_labeled, new_unlabeled = update_pools(
        labeled,
        unlabeled,
        selected,
    )

    validate_pool(
        dataset,
        new_labeled,
        new_unlabeled,
        validation,
        test,
        universe,
    )

    if len(new_labeled) != target:
        raise RuntimeError("Acquisition budget mismatch.")

    return {
        "dataset": dataset,
        "strategy": strategy,
        "previous_percentage": previous_percentage,
        "target_percentage": target_percentage,
        "query_size": query_size,
        "random_seed": seed_used,
        "selected": selected,
        "labeled": new_labeled,
        "unlabeled": new_unlabeled,
        "validation_sha256": _array_hash(validation),
        "test_sha256": _array_hash(test),
        "test_set_used_for_acquisition": False,
    }


def save_acquisition(result, output_directory):

    """Save a new acquisition without overwriting prior results."""

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    metadata = {}

    for key, value in result.items():

        if isinstance(value, np.ndarray):

            filename = f"{key}.npy"

            np.save(
                output_directory / filename,
                value,
                allow_pickle=False,
            )

            metadata[key] = {
                "file": filename,
                "count": len(value),
                "array_sha256": _array_hash(value),
            }

        else:
            metadata[key] = value

    with (
        output_directory / "acquisition.json"
    ).open("x", encoding="utf-8") as handle:

        json.dump(metadata, handle, indent=2)

    return metadata


def initialize_model(
    protocol,
    upstream_root,
    learning_rate=None,
    source_checkpoint=None,
    expected_checkpoint_sha256=None,
    expected_optimizer_iterations=None,
):

    """Initialize a model using an explicit checkpoint identity."""

    import tensorflow as tf

    from models.architecture_adapter import (
        build_model,
        restore_gru_compatibility,
    )

    from training.callbacks import sha256_file

    configured_lr = protocol["learning_rate"]

    if learning_rate is None:
        learning_rate = configured_lr

    if learning_rate is None:
        raise ValueError(
            "Explicit verified learning rate is required."
        )

    learning_rate = float(learning_rate)

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid learning rate.")

    if configured_lr is not None and not np.isclose(
        learning_rate,
        configured_lr,
        rtol=1e-7,
        atol=0,
    ):
        raise ValueError("Learning rate differs from protocol.")

    tf.keras.utils.set_random_seed(protocol["seed"])

    if protocol["initialization"] == "fresh":

        if source_checkpoint is not None:
            raise ValueError(
                "Fresh initialization cannot use a checkpoint."
            )

        model = build_model(
            upstream_root=upstream_root,
            dataset=protocol["dataset"],
            metadata_dimensions=protocol["metadata_dimensions"],
            learning_rate=learning_rate,
            compile_model=True,
        )

        restore_gru_compatibility(model)

        return model

    if source_checkpoint is None:
        raise ValueError("Source checkpoint is required.")

    if expected_checkpoint_sha256 is None:
        raise ValueError("Checkpoint SHA256 is required.")

    source_checkpoint = Path(source_checkpoint)

    if sha256_file(source_checkpoint) != expected_checkpoint_sha256:
        raise ValueError("Source checkpoint hash mismatch.")

    retain_optimizer = protocol["retain_optimizer"]

    if retain_optimizer and expected_optimizer_iterations is None:
        raise ValueError(
            "Expected optimizer iteration count is required."
        )

    # Safe deserialization only. No automatic unsafe fallback.
    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        source_model = tf.keras.models.load_model(
            source_checkpoint,
            compile=retain_optimizer,
            safe_mode=True,
        )

    for warning in captured:

        message = str(warning.message).lower()

        if (
            "optimizer" in message
            and (
                "skip" in message
                or "mismatch" in message
                or "not loading" in message
            )
        ):
            raise RuntimeError(
                f"Optimizer restoration warning: {warning.message}"
            )

        warnings.warn(
            str(warning.message),
            warning.category,
        )

    restore_gru_compatibility(source_model)

    if retain_optimizer:

        if source_model.optimizer is None:
            raise RuntimeError("Optimizer was not restored.")

        actual_iterations = int(
            source_model.optimizer.iterations.numpy()
        )

        if actual_iterations != expected_optimizer_iterations:
            raise RuntimeError(
                "Restored optimizer iteration count mismatch."
            )

        actual_lr = float(
            tf.keras.backend.get_value(
                source_model.optimizer.learning_rate
            )
        )

        if not np.isclose(
            actual_lr,
            learning_rate,
            rtol=1e-6,
            atol=0,
        ):
            raise RuntimeError(
                "Restored optimizer learning rate mismatch."
            )

        model = source_model

    else:

        model = build_model(
            upstream_root=upstream_root,
            dataset=protocol["dataset"],
            metadata_dimensions=protocol["metadata_dimensions"],
            learning_rate=learning_rate,
            compile_model=True,
        )

        restore_gru_compatibility(model)

        model.set_weights(source_model.get_weights())

        if int(model.optimizer.iterations.numpy()) != 0:
            raise RuntimeError(
                "Fresh optimizer has nonzero iterations."
            )

    if sha256_file(source_checkpoint) != expected_checkpoint_sha256:
        raise RuntimeError("Source checkpoint changed.")

    return model


def fit_round(
    model,
    protocol,
    X,
    metadata,
    labels,
    labeled,
    unlabeled,
    validation,
    test,
    universe,
    output_directory,
    acknowledge_training=False,
):

    """Train one new budget using its validated acquisition split.

    Automatic resume is deliberately not enabled until its
    experiment identity and state contract have been verified.
    """

    if not acknowledge_training:
        raise ValueError(
            "Explicit training acknowledgement is required."
        )

    from training.callbacks import PersistentCheckpoint

    labeled, unlabeled, validation, test = validate_pool(
        protocol["dataset"],
        labeled,
        unlabeled,
        validation,
        test,
        universe,
    )

    if len(labeled) != protocol["budget"]:
        raise ValueError("Incorrect training budget.")

    X = np.asarray(X)
    metadata = np.asarray(metadata)
    labels = np.asarray(labels)

    if not (
        len(X) == len(metadata) == len(labels)
    ):
        raise ValueError("Dataset array lengths differ.")

    universe = _indices(universe, "universe")

    if len(universe) != len(X) or not np.array_equal(
        np.sort(universe),
        np.arange(len(X)),
    ):
        raise ValueError(
            "Arrays must use original contiguous sample indices."
        )

    config = load_active_configuration()

    classes = config["datasets"][
        protocol["dataset"]
    ]["classes"]

    if labels.ndim != 2 or labels.shape[1] != classes:
        raise ValueError("One-hot labels are required.")

    if (
        not np.isin(labels, [0, 1]).all()
        or not np.all(labels.sum(axis=1) == 1)
    ):
        raise ValueError("Invalid one-hot labels.")

    if metadata.ndim != 2 or metadata.shape[1] != (
        protocol["metadata_dimensions"]
    ):
        raise ValueError("Incorrect metadata dimensions.")

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest = {
        "protocol": protocol,
        "labeled_sha256": _array_hash(labeled),
        "validation_sha256": _array_hash(validation),
        "test_sha256": _array_hash(test),
        "training_input_sha256": _array_hash(X[labeled]),
        "training_metadata_sha256": _array_hash(metadata[labeled]),
        "training_labels_sha256": _array_hash(labels[labeled]),
        "test_set_used_for_training": False,
        "test_set_used_for_validation": False,
    }

    with (
        output_directory / "active_learning_manifest.json"
    ).open("x", encoding="utf-8") as handle:

        json.dump(manifest, handle, indent=2)

    callback = PersistentCheckpoint(
        output_directory=output_directory,
        target_epochs=protocol["epochs"],
        snapshot_interval=1,
    )

    fit_kwargs = {
        "validation_data": (
            [X[validation], metadata[validation]],
            labels[validation],
        ),
        "epochs": protocol["epochs"],
        "initial_epoch": 0,
        "callbacks": [callback],
        "verbose": 1,
    }

    if protocol["batch_size"] is not None:
        fit_kwargs["batch_size"] = protocol["batch_size"]

    return model.fit(
        [X[labeled], metadata[labeled]],
        labels[labeled],
        **fit_kwargs,
    )


def evaluate_round_probabilities(
    labels,
    probabilities,
    dataset,
    evaluation_protocol,
):

    """Evaluate supplied predictions without model inference."""

    from evaluation.evaluate import evaluate_probabilities

    if evaluation_protocol not in (
        "active_learning_validation",
        "held_out_test",
    ):
        raise ValueError("Explicit evaluation protocol required.")

    classes = load_active_configuration()[
        "datasets"
    ][dataset]["classes"]

    labels = np.asarray(labels)

    if labels.ndim == 2:

        if (
            labels.shape[1] != classes
            or not np.isin(labels, [0, 1]).all()
            or not np.all(labels.sum(axis=1) == 1)
        ):
            raise ValueError("Invalid one-hot labels.")

        labels = np.argmax(labels, axis=1)

    metrics = evaluate_probabilities(
        labels,
        probabilities,
        classes,
    )

    return {
        "dataset": dataset,
        "evaluation_protocol": evaluation_protocol,
        "metrics": metrics,
    }
