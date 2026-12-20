"""Portable training for historical standalone experiments."""

import copy
import json
from pathlib import Path

import numpy as np

from models.architecture_adapter import (
    build_model,
    restore_gru_compatibility,
    verify_external_source
)

from training.callbacks import (
    PersistentCheckpoint,
    atomic_json,
    sha256_file,
    validate_resume_state
)


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs/standalone_training.json"
)


def load_experiment(configuration):
    """Load a historical experiment configuration."""
    document = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    experiments = document["experiments"]

    if configuration == "improvement_1_ts_m_initial":
        spec = copy.deepcopy(
            experiments["improvement_1_ts_m"]
        )

        spec["learning_rate"] = 0.01

        # The adjusted experiment's source hash does not apply.
        spec.pop("historical_script_sha256", None)

        spec["learning_rate_variant"] = "initial"

    elif configuration == "improvement_1_ts_m_adjusted":
        spec = copy.deepcopy(
            experiments["improvement_1_ts_m"]
        )

        spec["learning_rate_variant"] = "adjusted"

    elif configuration in experiments:
        spec = copy.deepcopy(experiments[configuration])

    else:
        raise ValueError(
            f"Unsupported experiment: {configuration}"
        )

    spec["configuration"] = configuration

    if spec["batch_size_policy"] != "omit_argument":
        raise ValueError("Unsupported batch-size policy.")

    if spec["validation_partition"] != "test":
        raise ValueError("Unexpected validation protocol.")

    return spec


def load_training_arrays(
    processed_directory,
    spec,
    metadata_directory=None
):
    """Load preprocessed historical arrays without reordering."""
    processed = Path(processed_directory).resolve()

    metadata = (
        Path(metadata_directory).resolve()
        if metadata_directory is not None
        else processed
    )

    arrays = {}
    input_hashes = {}

    for partition in ("train", "test"):
        count = spec[f"{partition}_samples"]

        expected_shapes = {
            "X": (count, spec["time_steps"], 1),
            "M": (count, spec["metadata_dimensions"]),
            "y": (count,)
        }

        for prefix, expected_shape in expected_shapes.items():
            name = f"{prefix}_{partition}"

            directory = (
                metadata if prefix == "M" else processed
            )

            path = directory / f"{name}.npy"

            before = sha256_file(path)
            array = np.load(path, allow_pickle=False)

            if sha256_file(path) != before:
                raise RuntimeError(
                    f"Input changed while reading: {path}"
                )

            if array.shape != expected_shape:
                raise ValueError(
                    f"{name}: expected {expected_shape}, "
                    f"received {array.shape}"
                )

            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite values: {name}")

            if prefix == "y":
                if not np.issubdtype(
                    array.dtype, np.integer
                ):
                    raise ValueError(
                        f"Labels must contain integer IDs: {name}"
                    )

                if np.any(array < 0) or np.any(
                    array >= spec["classes"]
                ):
                    raise ValueError(
                        f"Invalid class IDs: {name}"
                    )

            elif not np.issubdtype(
                array.dtype, np.floating
            ):
                raise ValueError(
                    f"Expected floating-point array: {name}"
                )

            arrays[name] = array

            input_hashes[name] = {
                "path": str(path),
                "sha256": before,
                "shape": list(array.shape),
                "dtype": str(array.dtype)
            }

    return arrays, input_hashes


def verify_model_contract(model, spec):
    """Verify model input/output contracts before training."""
    expected_inputs = [
        (None, spec["time_steps"], 1),
        (None, spec["metadata_dimensions"])
    ]

    actual_inputs = [
        tuple(tensor.shape) for tensor in model.inputs
    ]

    if actual_inputs != expected_inputs:
        raise RuntimeError("Model input contract mismatch.")

    if tuple(model.output_shape) != (
        None, spec["classes"]
    ):
        raise RuntimeError("Model output contract mismatch.")

    if restore_gru_compatibility(model) != 6:
        raise RuntimeError("Expected six GRU instances.")

    if model.optimizer is None:
        raise RuntimeError("Compiled optimizer is required.")


def train_standalone(
    configuration,
    upstream_root,
    processed_directory,
    output_directory,
    metadata_directory=None,
    resume=False,
    acknowledge_test_as_validation=False
):
    """Run an explicitly requested historical standalone experiment.

    Historical standalone experiments used the test partition
    for validation during training. These results are not
    independent held-out test estimates.
    """
    import tensorflow as tf

    if not acknowledge_test_as_validation:
        raise ValueError(
            "Historical test-as-validation must be "
            "explicitly acknowledged."
        )

    spec = load_experiment(configuration)

    upstream_root = Path(upstream_root).resolve()
    processed_directory = Path(processed_directory).resolve()
    output = Path(output_directory).resolve()

    protected_inputs = [
        upstream_root,
        processed_directory,
        Path(__file__).resolve().parents[1]
    ]

    if metadata_directory is not None:
        protected_inputs.append(
            Path(metadata_directory).resolve()
        )

    for protected in protected_inputs:
        if (
            output == protected
            or protected in output.parents
            or output in protected.parents
        ):
            raise ValueError(
                "Output must be separate from input and source trees."
            )

    verify_external_source(
        upstream_root, spec["dataset"]
    )

    arrays, input_hashes = load_training_arrays(
        processed_directory,
        spec,
        metadata_directory
    )

    tf.keras.utils.set_random_seed(spec["seed"])

    run_manifest = {
        "experiment": spec,
        "input_arrays": input_hashes,
        "upstream_root": str(upstream_root),
        "tensorflow_version": tf.__version__,
        "validation_protocol": "historical_test_as_validation",
        "independent_held_out_test": False,
        "batch_size_argument_omitted": True
    }

    manifest_path = output / "run_manifest.json"

    if resume:
        if not manifest_path.is_file():
            raise RuntimeError("Missing run manifest.")

        existing_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if existing_manifest != run_manifest:
            raise RuntimeError(
                "Resume configuration or input identity changed."
            )

        state = validate_resume_state(output)
        initial_epoch = state["completed_epochs"]

        if initial_epoch > spec["epochs"]:
            raise RuntimeError("Invalid resume epoch.")

        if initial_epoch == spec["epochs"]:
            return {
                "status": "already_completed",
                "completed_epochs": initial_epoch,
                "output_directory": str(output)
            }

        model = tf.keras.models.load_model(
            output / "checkpoints/latest_model.keras",
            compile=True,
            safe_mode=True
        )

    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(
                "Use a new empty output directory."
            )

        initial_epoch = 0

        model = build_model(
            upstream_root=upstream_root,
            dataset=spec["dataset"],
            metadata_dimensions=spec["metadata_dimensions"],
            learning_rate=spec["learning_rate"],
            compile_model=True
        )

    verify_model_contract(model, spec)

    actual_lr = float(
        tf.keras.backend.get_value(
            model.optimizer.learning_rate
        )
    )

    if not np.isclose(
        actual_lr, spec["learning_rate"],
        rtol=1e-6, atol=0.0
    ):
        raise RuntimeError("Optimizer learning-rate mismatch.")

    output.mkdir(parents=True, exist_ok=True)

    if not resume:
        atomic_json(manifest_path, run_manifest)

    y_train = tf.keras.utils.to_categorical(
        arrays["y_train"], spec["classes"]
    )

    y_test = tf.keras.utils.to_categorical(
        arrays["y_test"], spec["classes"]
    )

    callback = PersistentCheckpoint(
        output_directory=output,
        target_epochs=spec["epochs"],
        snapshot_interval=10
    )

    # Deliberately omit batch_size to preserve historical behavior.
    model.fit(
        [arrays["X_train"], arrays["M_train"]],
        y_train,
        epochs=spec["epochs"],
        initial_epoch=initial_epoch,
        validation_data=(
            [arrays["X_test"], arrays["M_test"]],
            y_test
        ),
        callbacks=[callback],
        verbose=1
    )

    final_state = validate_resume_state(output)

    if final_state["completed_epochs"] != spec["epochs"]:
        raise RuntimeError("Training did not complete.")

    for record in input_hashes.values():
        if sha256_file(record["path"]) != record["sha256"]:
            raise RuntimeError("Historical input changed.")

    return {
        "status": "completed",
        "completed_epochs": final_state["completed_epochs"],
        "output_directory": str(output),
        "validation_protocol": "historical_test_as_validation"
    }
