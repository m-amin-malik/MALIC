"""Deterministic checkpoint selection and provenance verification.

This module does not load models, execute inference, or train models.
Checkpoint identities are established using explicit file hashes.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def load_checkpoint_history(history_path):

    history = pd.read_csv(history_path)

    required = {
        "epoch",
        "val_accuracy",
    }

    if not required.issubset(history.columns):
        raise ValueError("Required history columns are missing.")

    if history.empty:
        raise ValueError("Training history is empty.")

    history = history.copy()

    for column in required:

        history[column] = pd.to_numeric(
            history[column],
            errors="raise",
        )

        if not np.isfinite(
            history[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"Nonfinite values in {column}."
            )

    epochs = history["epoch"].to_numpy(dtype=float)

    if np.any(epochs <= 0) or np.any(
        epochs != np.floor(epochs)
    ):

        raise ValueError("Epochs must be positive integers.")

    history["epoch"] = history["epoch"].astype(int)

    if history["epoch"].duplicated().any():
        raise ValueError("Duplicate training epochs.")

    history = history.sort_values(
        "epoch",
        kind="stable",
    ).reset_index(drop=True)

    expected = np.arange(1, len(history) + 1)

    if not np.array_equal(
        history["epoch"].to_numpy(),
        expected,
    ):

        raise ValueError("Training history is not contiguous.")

    accuracy = history["val_accuracy"].to_numpy()

    if np.any(accuracy < 0) or np.any(accuracy > 1):

        raise ValueError(
            "Validation accuracy must be a fraction in [0, 1]."
        )

    return history


def select_best_checkpoint(
    history_path,
    checkpoint_directory,
    filename_template="epoch_{epoch:04d}.keras",
):

    """Select the earliest epoch with maximum validation accuracy.

    If the exact selected checkpoint is unavailable, raise an error.
    Never silently substitute a different epoch.
    """

    history_path = Path(history_path).resolve()

    checkpoint_directory = Path(
        checkpoint_directory
    ).resolve()

    history_hash = sha256_file(history_path)

    history = load_checkpoint_history(history_path)

    ranked = history.sort_values(
        ["val_accuracy", "epoch"],
        ascending=[False, True],
        kind="stable",
    )

    selected = ranked.iloc[0]

    epoch = int(selected["epoch"])

    filename = filename_template.format(epoch=epoch)

    if Path(filename).name != filename:

        raise ValueError(
            "Checkpoint filename must not contain directories."
        )

    checkpoint_path = (
        checkpoint_directory / filename
    ).resolve()

    if checkpoint_path.parent != checkpoint_directory:

        raise ValueError(
            "Checkpoint resolves outside its directory."
        )

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Best validation epoch {epoch} has no saved "
            f"checkpoint: {filename}"
        )

    checkpoint_hash = sha256_file(checkpoint_path)

    if sha256_file(history_path) != history_hash:

        raise RuntimeError(
            "Training history changed during selection."
        )

    return {
        "selection_metric": "val_accuracy",
        "selection_direction": "maximum",
        "tie_breaking": "earliest_epoch",
        "selected_epoch": epoch,
        "validation_accuracy": float(
            selected["val_accuracy"]
        ),
        "history_rows": len(history),
        "history_path": str(history_path),
        "history_sha256": history_hash,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_size_bytes": (
            checkpoint_path.stat().st_size
        ),
        "optimizer_state_verified": False,
        "model_prediction_equivalence_verified": False,
        "test_metrics_used_for_selection": False,
        "partition_identity_independently_verified": False,
    }


def verify_checkpoint_selection(record):

    history_path = Path(record["history_path"])
    checkpoint_path = Path(record["checkpoint_path"])

    if sha256_file(history_path) != record["history_sha256"]:

        raise ValueError("Training history hash mismatch.")

    if sha256_file(
        checkpoint_path
    ) != record["checkpoint_sha256"]:

        raise ValueError("Checkpoint hash mismatch.")

    if checkpoint_path.stat().st_size != record[
        "checkpoint_size_bytes"
    ]:

        raise ValueError("Checkpoint size mismatch.")

    history = load_checkpoint_history(history_path)

    ranked = history.sort_values(
        ["val_accuracy", "epoch"],
        ascending=[False, True],
        kind="stable",
    )

    best = ranked.iloc[0]

    if int(best["epoch"]) != record["selected_epoch"]:

        raise ValueError("Selected epoch mismatch.")

    if float(best["val_accuracy"]) != record[
        "validation_accuracy"
    ]:

        raise ValueError("Selected validation accuracy mismatch.")

    if len(history) != record["history_rows"]:

        raise ValueError("Training history row count mismatch.")

    return True


def verify_source_manifest(root, source_hashes):

    """Verify explicitly supplied relative source-file identities."""

    root = Path(root).resolve()

    if not source_hashes:

        raise ValueError("Source manifest is empty.")

    verified = {}

    for relative_path, expected_hash in source_hashes.items():

        relative_path = Path(relative_path)

        if relative_path.is_absolute():

            raise ValueError(
                "Manifest paths must be relative."
            )

        path = (root / relative_path).resolve()

        if root not in path.parents:

            raise ValueError(
                "Manifest path escapes the supplied root."
            )

        if not path.is_file():

            raise FileNotFoundError(path)

        actual_hash = sha256_file(path)

        if actual_hash != expected_hash:

            raise ValueError(
                f"Source hash mismatch: {relative_path}"
            )

        verified[relative_path.as_posix()] = actual_hash

    return verified


def inspect_resume_artifacts(output_directory):

    """Inspect persisted training state without restoring a model.

    Artifact integrity is not proof of optimizer-state equivalence
    or exact continuation of a historical experiment.
    """

    output_directory = Path(
        output_directory
    ).resolve()

    required = (
        "latest_model.keras",
        "history.csv",
        "training_state.json",
    )

    missing = [
        name
        for name in required
        if not (output_directory / name).is_file()
    ]

    if missing:

        return {
            "artifacts_present": False,
            "missing_files": missing,
            "automatic_resume_approved": False,
        }

    from training.callbacks import validate_resume_state

    state = validate_resume_state(output_directory)

    return {
        "artifacts_present": True,
        "persisted_state_validation_passed": True,
        "state": state,
        "artifact_hashes": {
            name: sha256_file(output_directory / name)
            for name in required
        },
        "optimizer_state_equivalence_verified": False,
        "random_state_continuity_verified": False,
        "automatic_resume_approved": False,
    }


def save_checkpoint_provenance(record, output_path):

    """Persist a verified selection without overwriting an artifact."""

    verify_checkpoint_selection(record)

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            record,
            handle,
            indent=2,
            allow_nan=False,
        )

    return sha256_file(output_path)
