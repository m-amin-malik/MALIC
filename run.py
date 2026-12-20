"""Command-line interface for MALIC.

Run from the repository root:

    python run.py --help

Training requires explicit acknowledgement.
Importing this module does not execute experiments.
"""

import argparse
import json
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parent

DATASETS = ("TS-N", "TS-M", "SensEUR")

STRATEGIES = ("random", "least_confidence")

BUDGETS = (20, 40, 60, 80, 100)


def json_default(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )


def emit_json(result, output=None):

    content = json.dumps(
        result,
        indent=2,
        default=json_default,
        allow_nan=False,
    )

    if output is not None:

        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("x", encoding="utf-8") as handle:
            handle.write(content + "\n")

    print(content)


def load_array(path):

    return np.load(
        Path(path),
        allow_pickle=False,
    )


def read_json(path):

    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def safe_output(path):

    """Require experiment outputs outside the repository."""

    path = Path(path).resolve()

    if (
        path == REPOSITORY_ROOT
        or REPOSITORY_ROOT in path.parents
    ):
        raise ValueError(
            "Experiment outputs must be outside the repository."
        )

    return path


def command_config(args):

    allowed = {
        "architecture",
        "dataset_preprocessing",
        "dataset_splits",
        "metadata_embeddings",
        "standalone_training",
        "active_learning",
    }

    if args.name not in allowed:
        raise ValueError("Unsupported configuration.")

    config = read_json(
        REPOSITORY_ROOT
        / "configs"
        / f"{args.name}.json"
    )

    emit_json(config)


def command_protocol(args):

    from improvement_2.active_learning.protocols import get_protocol

    result = get_protocol(
        dataset=args.dataset,
        encoder=args.encoder,
        strategy=args.strategy,
        percentage=args.budget,
    )

    emit_json(result)


def command_train(args):

    if not args.acknowledge_training:
        raise ValueError(
            "Training requires --acknowledge-training."
        )

    if not args.acknowledge_test_as_validation:
        raise ValueError(
            "Historical standalone training requires "
            "--acknowledge-test-as-validation."
        )

    from training.train import train_standalone

    train_standalone(
        configuration=args.configuration,
        upstream_root=args.upstream_root,
        processed_directory=args.processed_directory,
        output_directory=safe_output(args.output_directory),
        metadata_directory=args.metadata_directory,
        resume=args.resume,
        acknowledge_test_as_validation=True,
    )


def command_acquire(args):

    from improvement_2.active_learning.workflow import (
        acquire_round,
        save_acquisition,
    )

    result = acquire_round(
        dataset=args.dataset,
        strategy=args.strategy,
        target_percentage=args.budget,
        labeled=load_array(args.labeled),
        unlabeled=load_array(args.unlabeled),
        validation=load_array(args.validation),
        test=load_array(args.test),
        universe=load_array(args.universe),
        probabilities=(
            load_array(args.probabilities)
            if args.probabilities else None
        ),
        prediction_indices=(
            load_array(args.prediction_indices)
            if args.prediction_indices else None
        ),
        random_seed=args.random_seed,
    )

    metadata = save_acquisition(
        result,
        safe_output(args.output_directory),
    )

    emit_json(metadata)


def command_active_train(args):

    if not args.acknowledge_training:
        raise ValueError(
            "Training requires --acknowledge-training."
        )

    from improvement_2.active_learning.protocols import get_protocol

    from improvement_2.active_learning.workflow import (
        initialize_model,
        fit_round,
        validate_pool,
    )

    protocol = get_protocol(
        dataset=args.dataset,
        encoder=args.encoder,
        strategy=args.strategy,
        percentage=args.budget,
    )

    X = load_array(args.features)
    metadata = load_array(args.metadata)
    labels = load_array(args.labels)

    labeled = load_array(args.labeled)
    unlabeled = load_array(args.unlabeled)
    validation = load_array(args.validation)
    test = load_array(args.test)
    universe = load_array(args.universe)

    validate_pool(
        args.dataset,
        labeled,
        unlabeled,
        validation,
        test,
        universe,
    )

    if len(labeled) != protocol["budget"]:
        raise ValueError("Incorrect labeled sample count.")

    output_directory = safe_output(
        args.output_directory
    )

    if output_directory.exists():
        raise FileExistsError(
            "Active learning output directory already exists. "
            "Automatic resume is not implemented."
        )

    model = initialize_model(
        protocol=protocol,
        upstream_root=args.upstream_root,
        learning_rate=args.learning_rate,
        source_checkpoint=args.source_checkpoint,
        expected_checkpoint_sha256=args.checkpoint_sha256,
        expected_optimizer_iterations=args.optimizer_iterations,
    )

    fit_round(
        model=model,
        protocol=protocol,
        X=X,
        metadata=metadata,
        labels=labels,
        labeled=labeled,
        unlabeled=unlabeled,
        validation=validation,
        test=test,
        universe=universe,
        output_directory=output_directory,
        acknowledge_training=True,
    )


def command_summarize(args):

    from evaluation.summarize_results import (
        summarize_history,
    )

    result = summarize_history(
        history=args.history,
        method=args.method,
        top_k=args.top_k,
    )

    emit_json(
        result,
        safe_output(args.output) if args.output else None,
    )


def command_evaluate(args):

    from evaluation.evaluate import evaluate_probabilities

    config = read_json(
        REPOSITORY_ROOT
        / "configs"
        / "active_learning.json"
    )

    classes = config["datasets"][
        args.dataset
    ]["classes"]

    metrics = evaluate_probabilities(
        load_array(args.labels),
        load_array(args.probabilities),
        classes,
    )

    result = {
        "dataset": args.dataset,
        "evaluation_protocol": args.evaluation_protocol,
        "partition_identity_independently_verified": False,
        "metrics": metrics,
    }

    emit_json(
        result,
        safe_output(args.output) if args.output else None,
    )


def add_pool_arguments(parser):

    parser.add_argument("--labeled", required=True)
    parser.add_argument("--unlabeled", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--universe", required=True)


def add_protocol_arguments(parser):

    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True,
    )

    parser.add_argument(
        "--encoder",
        choices=("minilm", "mpnet"),
        required=True,
    )

    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        required=True,
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=BUDGETS,
        required=True,
    )


def build_parser():

    parser = argparse.ArgumentParser(
        description="MALIC research workflow"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # Configuration inspection

    config = commands.add_parser(
        "config",
        help="Inspect a research configuration",
    )

    config.add_argument(
        "name",
        choices=(
            "architecture",
            "dataset_preprocessing",
            "dataset_splits",
            "metadata_embeddings",
            "standalone_training",
            "active_learning",
        ),
    )

    config.set_defaults(handler=command_config)

    # Active learning protocol inspection

    protocol = commands.add_parser(
        "protocol",
        help="Inspect active learning initialization",
    )

    add_protocol_arguments(protocol)

    protocol.set_defaults(handler=command_protocol)

    # Standalone training

    train = commands.add_parser(
        "train",
        help="Execute standalone model training",
    )

    train.add_argument("--configuration", required=True)
    train.add_argument("--upstream-root", required=True)
    train.add_argument("--processed-directory", required=True)
    train.add_argument("--metadata-directory")
    train.add_argument("--output-directory", required=True)

    train.add_argument(
        "--resume",
        action="store_true",
    )

    train.add_argument(
        "--acknowledge-training",
        action="store_true",
    )

    train.add_argument(
        "--acknowledge-test-as-validation",
        action="store_true",
    )

    train.set_defaults(handler=command_train)

    # Active learning acquisition

    acquire = commands.add_parser(
        "acquire",
        help="Perform an active learning acquisition round",
    )

    acquire.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True,
    )

    acquire.add_argument(
        "--strategy",
        choices=STRATEGIES,
        required=True,
    )

    acquire.add_argument(
        "--budget",
        type=int,
        choices=(40, 60, 80, 100),
        required=True,
    )

    add_pool_arguments(acquire)

    acquire.add_argument("--probabilities")
    acquire.add_argument("--prediction-indices")
    acquire.add_argument("--random-seed", type=int)

    acquire.add_argument(
        "--output-directory",
        required=True,
    )

    acquire.set_defaults(handler=command_acquire)

    # Active learning training

    active = commands.add_parser(
        "active-train",
        help="Train one active learning budget",
    )

    add_protocol_arguments(active)
    add_pool_arguments(active)

    active.add_argument("--features", required=True)
    active.add_argument("--metadata", required=True)
    active.add_argument("--labels", required=True)
    active.add_argument("--upstream-root", required=True)
    active.add_argument("--output-directory", required=True)

    active.add_argument("--learning-rate", type=float)
    active.add_argument("--source-checkpoint")
    active.add_argument("--checkpoint-sha256")
    active.add_argument("--optimizer-iterations", type=int)

    active.add_argument(
        "--acknowledge-training",
        action="store_true",
    )

    active.set_defaults(handler=command_active_train)

    # Historical result summarization

    summary = commands.add_parser(
        "summarize",
        help="Summarize historical metric histories",
    )

    summary.add_argument("--history", required=True)

    summary.add_argument(
        "--method",
        choices=(
            "baseline_independent_top_k",
            "accuracy_selected_top_k",
        ),
        required=True,
    )

    summary.add_argument("--top-k", type=int, default=5)
    summary.add_argument("--output")

    summary.set_defaults(handler=command_summarize)

    # Evaluation from saved probabilities

    evaluate = commands.add_parser(
        "evaluate",
        help="Evaluate saved classification probabilities",
    )

    evaluate.add_argument(
        "--dataset",
        choices=DATASETS,
        required=True,
    )

    evaluate.add_argument("--labels", required=True)
    evaluate.add_argument("--probabilities", required=True)

    evaluate.add_argument(
        "--evaluation-protocol",
        choices=(
            "historical_test_as_validation",
            "active_learning_validation",
            "independent_held_out_test",
        ),
        required=True,
    )

    evaluate.add_argument("--output")

    evaluate.set_defaults(handler=command_evaluate)

    return parser


def main(argv=None):

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        args.handler(args)

    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        KeyError,
    ) as exc:

        parser.exit(
            status=2,
            message=f"Error: {exc}\n",
        )


if __name__ == "__main__":
    main()
