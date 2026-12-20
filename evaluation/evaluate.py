"""Classification metrics and explicit trained-model evaluation."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def validate_labels(labels, num_classes, name="labels"):
    """Validate integer class IDs without changing their ordering."""

    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2.")

    labels = np.asarray(labels)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{name} must be a nonempty 1-D array.")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} must contain integer class IDs.")

    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(f"Invalid class IDs in {name}.")

    return labels


def validate_probabilities(probabilities, num_classes):
    """Validate a multiclass probability matrix."""

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if (
        probabilities.ndim != 2
        or probabilities.shape[0] == 0
        or probabilities.shape[1] != num_classes
    ):
        raise ValueError("Invalid probability matrix shape.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Probabilities must be between zero and one.")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        rtol=0.0,
        atol=1e-4
    ):
        raise ValueError("Probability rows must sum to one.")

    return probabilities


def classification_metrics(y_true, y_pred, num_classes):
    """Compute accuracy, macro-F1 and weighted-F1.

    Metrics are returned as fractions between zero and one.
    Macro-F1 explicitly includes the complete configured class set.
    """

    y_true = validate_labels(
        y_true, num_classes, "y_true"
    )

    y_pred = validate_labels(
        y_pred, num_classes, "y_pred"
    )

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction and target shapes differ.")

    classes = list(range(num_classes))

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=classes,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=classes,
                average="weighted",
                zero_division=0
            )
        ),

        "samples": int(y_true.size),

        "num_classes": num_classes,

        "observed_target_classes": int(
            np.unique(y_true).size
        ),

        "macro_f1_class_policy": "all_configured_classes",

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=classes
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=classes,
            output_dict=True,
            zero_division=0
        )
    }


def evaluate_probabilities(
    y_true,
    probabilities,
    num_classes
):
    """Evaluate already available model probabilities."""

    probabilities = validate_probabilities(
        probabilities, num_classes
    )

    y_pred = np.argmax(
        probabilities, axis=1
    ).astype(np.int64)

    return classification_metrics(
        y_true, y_pred, num_classes
    )


def evaluate_model(
    model,
    X,
    metadata,
    y_true,
    num_classes,
    evaluation_protocol,
    batch_size=32
):
    """Run explicit inference on a caller-provided partition.

    This function does not establish partition independence.
    The caller must supply the correct experimental protocol.
    """

    allowed_protocols = {
        "historical_test_as_validation",
        "validation",
        "independent_held_out_test"
    }

    if evaluation_protocol not in allowed_protocols:
        raise ValueError("Unsupported evaluation protocol.")

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")

    X = np.asarray(X)
    metadata = np.asarray(metadata)

    y_true = validate_labels(
        y_true, num_classes, "y_true"
    )

    if X.ndim != 3 or metadata.ndim != 2:
        raise ValueError("Invalid model input dimensions.")

    if not (
        X.shape[0]
        == metadata.shape[0]
        == y_true.shape[0]
    ):
        raise ValueError("Input sample counts differ.")

    if not (
        np.isfinite(X).all()
        and np.isfinite(metadata).all()
    ):
        raise ValueError("Non-finite model inputs.")

    probabilities = model.predict(
        [X, metadata],
        batch_size=batch_size,
        verbose=0
    )

    result = evaluate_probabilities(
        y_true,
        probabilities,
        num_classes
    )

    result["evaluation_protocol"] = evaluation_protocol

    result["independent_held_out_test_claimed_by_caller"] = (
        evaluation_protocol == "independent_held_out_test"
    )

    result["partition_independence_verified"] = False

    return result
