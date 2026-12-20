"""Portable adapter for the externally supplied DeepMetaIoT architecture.

The original architecture source is not distributed with this module.
Only the required functions from the verified upstream checkout are
loaded into memory.

Use an independently obtained, trusted upstream checkout.
Source verification is not a sandbox or a redistribution license.
"""

from pathlib import Path
import ast
import hashlib
import json
import math
import subprocess


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "architecture.json"
)


def load_architecture_config():
    return json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )


def verify_external_source(upstream_root, dataset):
    """Verify the pinned commit and selected source bytes."""

    config = load_architecture_config()

    if dataset not in config["datasets"]:
        raise ValueError(f"Unsupported dataset: {dataset}")

    root = Path(upstream_root).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(root)

    actual_commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True
    ).stdout.strip()

    if actual_commit != config["upstream_commit"]:
        raise ValueError(
            "Upstream repository commit does not match."
        )

    relative_path = config["datasets"][dataset]["source_file"]
    source_path = root / relative_path

    source_bytes = source_path.read_bytes()

    digest = hashlib.sha256(source_bytes).hexdigest()

    expected = config["upstream_source_sha256"][relative_path]

    if digest != expected:
        raise ValueError(
            f"Upstream source hash mismatch: {relative_path}"
        )

    return source_path, source_bytes.decode("utf-8")


class GRUCompatibility(ast.NodeTransformer):
    """Apply the historical non-cuDNN GRU setting."""

    def visit_Call(self, node):

        self.generic_visit(node)

        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "GRU"
        ):

            existing = [
                item for item in node.keywords
                if item.arg == "use_cudnn"
            ]

            if existing:
                raise ValueError(
                    "Unexpected upstream GRU configuration."
                )

            node.keywords.append(
                ast.keyword(
                    arg="use_cudnn",
                    value=ast.Constant(False)
                )
            )

        return node


def extract_architecture_module(source):
    """Extract only the three required architecture definitions."""

    config = load_architecture_config()

    required = set(
        config["required_architecture_functions"]
    )

    tree = ast.parse(source)

    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in required
    ]

    if (
        len(selected) != len(required)
        or {node.name for node in selected} != required
    ):
        raise ValueError(
            "Required architecture definitions not found."
        )

    module = ast.Module(
        body=selected,
        type_ignores=[]
    )

    module = GRUCompatibility().visit(module)

    return ast.fix_missing_locations(module)


def load_external_architecture(upstream_root, dataset):
    """Load verified architecture functions without running main()."""

    source_path, source = verify_external_source(
        upstream_root, dataset
    )

    module = extract_architecture_module(source)

    import numpy as np
    import tensorflow as tf

    layers = tf.keras.layers

    namespace = {
        "tf": tf,
        "np": np,
        "Conv1D": layers.Conv1D,
        "MaxPooling1D": layers.MaxPooling1D,
        "GlobalAveragePooling1D":
            layers.GlobalAveragePooling1D,
        "GRU": layers.GRU,
        "Bidirectional": layers.Bidirectional,
        "BatchNormalization": layers.BatchNormalization,
        "Dropout": layers.Dropout,
        "LayerNormalization": layers.LayerNormalization,
        "ReLU": layers.ReLU,
        "Add": layers.Add,
        "Dense": layers.Dense,
        "concatenate": layers.concatenate
    }

    exec(
        compile(module, str(source_path), "exec"),
        namespace
    )

    return {
        name: namespace[name]
        for name in (
            "conv_block",
            "time_series_encoder",
            "cross_residual_dense_block"
        )
    }


def build_model(
    upstream_root,
    dataset,
    metadata_dimensions,
    learning_rate,
    compile_model=True
):
    """Construct a model using the historical architecture contract."""

    config = load_architecture_config()

    if dataset not in config["datasets"]:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if (
        isinstance(metadata_dimensions, bool)
        or not isinstance(metadata_dimensions, int)
        or metadata_dimensions not in
            config["supported_metadata_dimensions"]
    ):
        raise ValueError(
            "Metadata dimensions must be 384 or 768."
        )

    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "Learning rate must be positive and finite."
        )

    external = load_external_architecture(
        upstream_root, dataset
    )

    import tensorflow as tf

    layers = tf.keras.layers
    spec = config["datasets"][dataset]

    ts_input = layers.Input(
        shape=(spec["time_steps"], 1)
    )

    meta_input = layers.Input(
        shape=(metadata_dimensions,)
    )

    if spec["mask_value"] is None:

        temporal_input = ts_input

    else:

        temporal_input = layers.Masking(
            mask_value=spec["mask_value"]
        )(ts_input)

    temporal_features = external[
        "time_series_encoder"
    ](temporal_input)

    metadata_features = meta_input

    fusion = external["cross_residual_dense_block"]

    temporal_to_metadata = fusion(
        temporal_features,
        metadata_features
    )

    metadata_to_temporal = fusion(
        metadata_features,
        temporal_features
    )

    fused = layers.concatenate([
        temporal_to_metadata,
        metadata_to_temporal
    ])

    output = layers.Dense(
        spec["classes"],
        activation="softmax"
    )(fused)

    model = tf.keras.Model(
        inputs=[ts_input, meta_input],
        outputs=output
    )

    if compile_model:

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=learning_rate
            ),
            loss=tf.keras.losses.CategoricalCrossentropy(
                from_logits=False,
                label_smoothing=0.0
            ),
            metrics=[
                "accuracy",
                tf.keras.metrics.F1Score(
                    average="macro",
                    name="f1_score_macro"
                ),
                tf.keras.metrics.F1Score(
                    average="weighted",
                    name="f1_score_avg"
                )
            ]
        )

    return model


def restore_gru_compatibility(model):
    """Restore the historical GRU setting after checkpoint loading."""

    import tensorflow as tf

    visited = set()
    restored = 0

    def visit(layer):

        nonlocal restored

        if id(layer) in visited:
            return

        visited.add(id(layer))

        if isinstance(layer, tf.keras.layers.GRU):

            if not hasattr(layer, "use_cudnn"):
                raise RuntimeError(
                    "GRU use_cudnn attribute unavailable."
                )

            layer.use_cudnn = False
            restored += 1

        for child in getattr(layer, "layers", []):
            visit(child)

        for attribute in (
            "forward_layer",
            "backward_layer",
            "layer"
        ):

            child = getattr(layer, attribute, None)

            if isinstance(child, tf.keras.layers.Layer):
                visit(child)

    visit(model)

    if restored == 0:
        raise ValueError("No GRU layers found in model.")

    return restored
