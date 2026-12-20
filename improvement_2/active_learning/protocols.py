"""Active learning protocols recovered from historical experiments."""

import json
from pathlib import Path

CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "active_learning.json"
)

PERCENTAGES = (20, 40, 60, 80, 100)

SUPPORTED_STRATEGIES = (
    "random",
    "least_confidence",
)

SUPPORTED_ENCODERS = (
    "minilm",
    "mpnet",
)


def load_active_configuration():
    """Load verified active learning configuration."""

    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def get_budget(dataset, percentage):
    """Return exact historical sample budget."""

    config = load_active_configuration()

    if dataset not in config["datasets"]:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if percentage not in PERCENTAGES:
        raise ValueError(f"Unsupported budget: {percentage}")

    return int(
        config["datasets"][dataset]["budgets"][
            PERCENTAGES.index(percentage)
        ]
    )


def get_protocol(dataset, encoder, strategy, percentage):
    """Resolve dataset-specific initialization requirements.

    Historical checkpoint identities must be supplied explicitly.
    Newly generated checkpoints are not assigned historical epochs.
    """

    encoder = encoder.lower()

    if encoder not in SUPPORTED_ENCODERS:
        raise ValueError(f"Unsupported encoder: {encoder}")

    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported strategy: {strategy}")

    budget = get_budget(dataset, percentage)

    if encoder == "mpnet":

        if dataset not in ("TS-N", "SensEUR"):
            raise ValueError(
                "Combined MPNet protocol was not established "
                "for this dataset."
            )

        if strategy != "least_confidence":
            raise ValueError(
                "Historical combined MPNet workflow supports "
                "least confidence only."
            )

    if percentage == 20:

        initialization = "fresh"
        source_percentage = None
        retain_optimizer = False

    elif encoder == "mpnet" and dataset == "TS-N":

        initialization = "sequential_warm_start"

        source_percentage = PERCENTAGES[
            PERCENTAGES.index(percentage) - 1
        ]

        retain_optimizer = True

    elif dataset == "TS-M":

        initialization = "frozen_initial_weights"
        source_percentage = 20
        retain_optimizer = False

    else:

        initialization = "frozen_initial_checkpoint"
        source_percentage = 20
        retain_optimizer = True

    # Historical TS-N MiniLM fit calls omit batch_size.
    # The initial TS-M fit call also omits batch_size.
    omit_batch_size = (
        encoder == "minilm"
        and (
            dataset == "TS-N"
            or (dataset == "TS-M" and percentage == 20)
        )
    )

    return {
        "dataset": dataset,
        "encoder": encoder,
        "strategy": strategy,
        "percentage": percentage,
        "budget": budget,
        "seed": 100,
        "metadata_dimensions": (
            384 if encoder == "minilm" else 768
        ),
        "initialization": initialization,
        "source_percentage": source_percentage,
        "retain_optimizer": retain_optimizer,
        "batch_size": None if omit_batch_size else 32,
        "epochs": 200,
        "learning_rate": (
            None if dataset == "TS-M" else 0.0001
        ),
        "requires_explicit_checkpoint_identity": (
            percentage != 20
        ),
        "evaluation_protocol": "active_learning_validation",
    }


def get_random_round_seed(dataset, percentage):
    """Return independently established acquisition seeds.

    Only the recovered TS-N schedule is encoded here.
    Other datasets require explicit verified seed values.
    """

    if dataset == "TS-N":

        schedule = {
            40: 101,
            60: 102,
            80: 103,
        }

        return schedule.get(percentage)

    return None
