"""Reconstruct historical standalone epoch-based summaries."""

from pathlib import Path

import numpy as np
import pandas as pd


METRIC_COLUMNS = {
    "accuracy": "val_accuracy",
    "macro_f1": "val_f1_score_macro",
    "weighted_f1": "val_f1_score_avg"
}


def load_history(history):
    """Load and validate epoch-level historical metrics."""

    if isinstance(history, pd.DataFrame):
        frame = history.copy()
    else:
        frame = pd.read_csv(Path(history))

    required = {"epoch", *METRIC_COLUMNS.values()}

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing history columns: {sorted(missing)}"
        )

    if frame.empty:
        raise ValueError("Empty training history.")

    for column in required:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise"
        )

        if not np.isfinite(
            frame[column].to_numpy()
        ).all():
            raise ValueError(f"Non-finite history: {column}")

    epochs = frame["epoch"].to_numpy()

    if np.any(epochs < 1) or np.any(
        epochs != np.floor(epochs)
    ):
        raise ValueError("Invalid epoch identifiers.")

    frame["epoch"] = frame["epoch"].astype(np.int64)

    for column in METRIC_COLUMNS.values():

        if (
            (frame[column] < 0).any()
            or (frame[column] > 1).any()
        ):
            raise ValueError(
                f"Expected fractional metric values: {column}"
            )

    return frame


def metric_statistics(values):
    """Return percentage statistics using sample standard deviation."""

    values = np.asarray(values, dtype=np.float64)

    if values.size < 2:
        raise ValueError("At least two values are required.")

    return {
        "mean_percent": float(
            np.mean(values) * 100
        ),

        "std_percent": float(
            np.std(values, ddof=1) * 100
        ),

        "count": int(values.size)
    }


def summarize_history(
    history,
    method,
    top_k=5
):
    """Summarize historical test-as-validation epoch metrics."""

    if type(top_k) is not int or top_k < 2:
        raise ValueError("top_k must be an integer >= 2.")

    frame = load_history(history)

    if method == "baseline_independent_top_k":

        # Historical baseline selected each metric independently.
        # Reject ambiguous duplicate epochs rather than silently
        # modifying the historical input.
        if frame["epoch"].duplicated().any():
            raise ValueError(
                "Duplicate baseline history epochs."
            )

        selected = {
            metric: frame.nlargest(
                top_k,
                column,
                keep="first"
            )
            for metric, column in METRIC_COLUMNS.items()
        }

        selection_policy = "independent_per_metric"

    elif method == "accuracy_selected_top_k":

        # Historical MPNet procedure.
        frame = (
            frame.sort_values(
                "epoch",
                kind="stable"
            )
            .drop_duplicates(
                "epoch",
                keep="last"
            )
        )

        common = frame.nlargest(
            top_k,
            "val_accuracy",
            keep="first"
        )

        selected = {
            metric: common
            for metric in METRIC_COLUMNS
        }

        selection_policy = "common_accuracy_selected_epochs"

    else:
        raise ValueError(
            f"Unsupported summarization method: {method}"
        )

    if len(frame) < top_k:
        raise ValueError("Insufficient history epochs.")

    metrics = {}

    for metric, column in METRIC_COLUMNS.items():

        rows = selected[metric]

        statistics = metric_statistics(
            rows[column].to_numpy()
        )

        cutoff = float(rows[column].min())

        ranking_column = (
            column
            if method == "baseline_independent_top_k"
            else "val_accuracy"
        )

        ranking_cutoff = float(
            rows[ranking_column].min()
        )

        tied_epochs = frame.loc[
            frame[ranking_column] == ranking_cutoff,
            "epoch"
        ].astype(int).tolist()

        selected_tied_epochs = rows.loc[
            rows[ranking_column] == ranking_cutoff,
            "epoch"
        ].astype(int).tolist()

        metrics[metric] = {
            **statistics,

            "selected_epochs": sorted(
                rows["epoch"].astype(int).tolist()
            ),

            "metric_minimum_selected_value": cutoff,

            "ranking_cutoff": ranking_cutoff,

            "ranking_cutoff_tied_epochs": sorted(
                tied_epochs
            ),

            "ranking_cutoff_selection_ambiguous": (
                len(tied_epochs) > len(selected_tied_epochs)
            )
        }

    return {
        "method": method,
        "selection_policy": selection_policy,
        "top_k": top_k,
        "history_rows": int(len(frame)),
        "metrics": metrics,
        "evaluation_protocol": "historical_test_as_validation",
        "independent_held_out_test": False,
        "variability_type": "across_selected_epochs",
        "independent_seed_variability": False
    }


def compare_with_benchmarks(
    experiment_metrics,
    published_paper_metrics,
    reproduced_baseline_metrics=None
):
    """Compare percentage metrics with the published paper first.

    Missing published metrics remain unavailable.
    Differences are expressed in percentage points.
    Protocol comparability must be established separately.
    """

    comparison = {}

    for metric in METRIC_COLUMNS:

        experiment = experiment_metrics.get(metric)

        published = published_paper_metrics.get(metric)

        reproduced = (
            reproduced_baseline_metrics.get(metric)
            if reproduced_baseline_metrics is not None
            else None
        )

        for value in (
            experiment,
            published,
            reproduced
        ):

            if value is not None and (
                not np.isfinite(value)
                or not 0 <= value <= 100
            ):
                raise ValueError(
                    f"Invalid percentage for {metric}"
                )

        comparison[metric] = {
            "experiment_percent": experiment,

            "published_paper_percent": published,

            "reproduced_baseline_percent": reproduced,

            "difference_vs_paper_pp": (
                float(experiment - published)
                if experiment is not None
                and published is not None
                else None
            ),

            "difference_vs_reproduction_pp": (
                float(experiment - reproduced)
                if experiment is not None
                and reproduced is not None
                else None
            )
        }

    return {
        "primary_benchmark": "original_published_DeepMetaIoT",
        "secondary_benchmark": "own_reproduction",
        "protocol_comparability_verified": False,
        "metrics": comparison
    }
