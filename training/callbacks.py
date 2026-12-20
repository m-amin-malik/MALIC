"""Persistent checkpoints and epoch-level training history."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path

import tensorflow as tf


def sha256_file(path):
    """Calculate a file SHA256 without loading it entirely into memory."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def atomic_json(path, content):
    """Replace a JSON file only after its temporary file is written."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(content, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    os.replace(temporary, path)


def read_history(path):
    """Read persisted epoch records."""
    path = Path(path)

    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def validate_resume_state(output_directory):
    """Reject incomplete or inconsistent checkpoint transactions."""
    root = Path(output_directory)

    latest = root / "checkpoints/latest_model.keras"
    state_path = root / "checkpoints/training_state.json"
    history_path = root / "results/history.csv"

    if not all(
        path.is_file()
        for path in (latest, state_path, history_path)
    ):
        raise RuntimeError("Incomplete resume artifacts.")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    completed = state["completed_epochs"]

    if type(completed) is not int or completed < 1:
        raise RuntimeError("Invalid completed epoch count.")

    if sha256_file(latest) != state["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint identity mismatch.")

    if sha256_file(history_path) != state["history_sha256"]:
        raise RuntimeError("History identity mismatch.")

    rows = read_history(history_path)

    if [int(row["epoch"]) for row in rows] != list(
        range(1, completed + 1)
    ):
        raise RuntimeError("History epoch sequence is inconsistent.")

    return state


class PersistentCheckpoint(tf.keras.callbacks.Callback):
    """Save full models, periodic snapshots and metric history."""

    def __init__(
        self,
        output_directory,
        target_epochs,
        snapshot_interval=10
    ):
        super().__init__()

        self.root = Path(output_directory)
        self.target_epochs = int(target_epochs)
        self.snapshot_interval = int(snapshot_interval)

        if self.target_epochs < 1 or self.snapshot_interval < 1:
            raise ValueError("Epoch counts must be positive.")

        self.checkpoints = self.root / "checkpoints"
        self.results = self.root / "results"

        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)

        self.latest = self.checkpoints / "latest_model.keras"
        self.state = self.checkpoints / "training_state.json"
        self.history = self.results / "history.csv"

    def on_epoch_end(self, epoch, logs=None):
        completed = int(epoch) + 1
        logs = logs or {}

        row = {"epoch": completed}

        for key, value in logs.items():
            number = float(value)

            if not math.isfinite(number):
                raise RuntimeError(
                    f"Non-finite metric at epoch {completed}: {key}"
                )

            row[key] = number

        required = {
            "accuracy", "f1_score_macro", "f1_score_avg",
            "loss", "val_accuracy", "val_f1_score_macro",
            "val_f1_score_avg", "val_loss"
        }

        if not required.issubset(row):
            raise RuntimeError("Required training metrics are missing.")

        existing = read_history(self.history)

        if [int(r["epoch"]) for r in existing] != list(
            range(1, completed)
        ):
            raise RuntimeError("Unexpected history sequence.")

        if existing and set(existing[0]) != set(row):
            raise RuntimeError("Training metric schema changed.")

        existing.append(row)

        pending = self.checkpoints / "latest_pending.keras"
        self.model.save(pending)
        os.replace(pending, self.latest)

        if (
            completed % self.snapshot_interval == 0
            or completed == self.target_epochs
        ):
            snapshot = self.checkpoints / (
                f"epoch_{completed:04d}.keras"
            )

            if snapshot.exists():
                raise FileExistsError(snapshot)

            snapshot_pending = snapshot.with_name(
                snapshot.stem + "_pending.keras"
            )

            self.model.save(snapshot_pending)
            os.replace(snapshot_pending, snapshot)

        history_pending = self.history.with_suffix(".csv.tmp")

        with history_pending.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(row)
            )
            writer.writeheader()
            writer.writerows(existing)

        os.replace(history_pending, self.history)

        atomic_json(
            self.state,
            {
                "completed_epochs": completed,
                "checkpoint_sha256": sha256_file(self.latest),
                "history_sha256": sha256_file(self.history)
            }
        )
