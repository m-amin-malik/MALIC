"""Portable semantic metadata embedding generation.

Research:
Enhancing DeepMetaIoT with Semantic Metadata Embeddings
and Uncertainty-Based Active Learning for IoT Sensor
Classification.

This module is a portable implementation based on the
verified MPNet embedding configuration used in the
historical research experiments.

Dataset-specific metadata preprocessing must be performed
separately before calling this module.
"""

from pathlib import Path
from typing import Sequence

import numpy as np


MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIMENSION = 768
BATCH_SIZE = 32


def generate_embeddings(
    metadata: Sequence[str],
    device=None,
    revision=None,
    show_progress_bar=True,
) -> np.ndarray:
    """Generate normalized float32 MPNet embeddings.

    Metadata must be provided in the original sample order.
    No metadata cleaning, sorting, or deduplication is
    performed by this function.
    """

    from sentence_transformers import SentenceTransformer

    if isinstance(metadata, (str, bytes)):
        raise TypeError(
            "Metadata must be a sequence of strings."
        )

    texts = list(metadata)

    if not texts:
        raise ValueError("Metadata cannot be empty.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError(
            "All metadata entries must be strings."
        )

    model_options = {}

    if device is not None:
        model_options["device"] = device

    if revision is not None:
        model_options["revision"] = revision

    model = SentenceTransformer(
        MODEL_NAME,
        **model_options,
    )

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        len(texts),
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Expected {expected_shape}, "
            f"received {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
        rtol=1e-4,
    ):
        raise ValueError(
            "Embeddings are not unit normalized."
        )

    return embeddings


def save_embeddings(
    embeddings: np.ndarray,
    output_path,
    overwrite=False,
) -> Path:
    """Save generated embeddings as a NumPy array."""

    path = Path(output_path)

    if path.suffix.lower() != ".npy":
        raise ValueError(
            "Output path must end in .npy."
        )

    if path.exists() and not overwrite:
        raise FileExistsError(path)

    array = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if (
        array.ndim != 2
        or array.shape[1] != EMBEDDING_DIMENSION
    ):
        raise ValueError(
            "Expected an array with 768 columns."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "wb" if overwrite else "xb"
    ) as handle:
        np.save(
            handle,
            array,
            allow_pickle=False,
        )

    return path
