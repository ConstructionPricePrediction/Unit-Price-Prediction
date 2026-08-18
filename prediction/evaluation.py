from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    root_mean_squared_error,
)

from prediction.features import as_jsonable, composite_key


PRICE_BUCKET_BINS = [0, 1, 10, 100, 1_000, 10_000, 100_000, np.inf]
PRICE_BUCKET_LABELS = ["0-1", "1-10", "10-100", "100-1k", "1k-10k", "10k-100k", "100k+"]
LOWER_IS_BETTER_METRICS = {
    "mae",
    "rmse",
    "floored_p50_absolute_percentage_error",
    "floored_p90_absolute_percentage_error",
}
HIGHER_IS_BETTER_METRICS = {
    "floored_within_25_percent_accuracy",
    "r2",
}
BASELINE_COMPARISON_NOTE = (
    "Positive absolute_improvement means the model did better than the baseline. "
    "For error metrics lower is better; for accuracy and r2 metrics higher is better."
)


def regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    metric_price_floor: float = 10.0,
) -> dict[str, float]:
    y_true_array = np.asarray(y_true, dtype="float64")
    y_pred_array = np.asarray(y_pred, dtype="float64")
    nonzero = y_true_array > 0
    absolute_percentage_error = np.abs(
        (y_true_array[nonzero] - y_pred_array[nonzero]) / y_true_array[nonzero]
    )

    floored_true = y_true_array[nonzero]
    floored_subset_mask = floored_true >= float(metric_price_floor)
    floored_ape = absolute_percentage_error[floored_subset_mask]
    has_floored = bool(len(floored_ape))
    floored_p50_ape = float(np.quantile(floored_ape, 0.5)) if has_floored else 0.0
    floored_p90_ape = float(np.quantile(floored_ape, 0.9)) if has_floored else 0.0
    return {
        "mae": float(mean_absolute_error(y_true_array, y_pred_array)),
        "rmse": float(root_mean_squared_error(y_true_array, y_pred_array)),
        "floored_p50_absolute_percentage_error": floored_p50_ape,
        "floored_p90_absolute_percentage_error": floored_p90_ape,
        "floored_within_25_percent_accuracy": tolerance_accuracy(floored_ape, 0.25),
        "r2": float(r2_score(y_true_array, y_pred_array)),
    }


def model_selection_score(
    metrics: dict[str, float],
    selection_metric: str = "floored_p90_absolute_percentage_error",
) -> float:
    if selection_metric not in metrics:
        valid_metrics = sorted(LOWER_IS_BETTER_METRICS | HIGHER_IS_BETTER_METRICS)
        raise ValueError(
            f"Unsupported model selection metric {selection_metric!r}. "
            f"Choose one of: {', '.join(valid_metrics)}"
        )

    value = float(metrics[selection_metric])
    if selection_metric in HIGHER_IS_BETTER_METRICS:
        return -value
    return value


def tolerance_accuracy(
    absolute_percentage_error: np.ndarray, threshold: float
) -> float:
    if not len(absolute_percentage_error):
        return 0.0
    return float(np.mean(absolute_percentage_error <= threshold))


def price_bucket_metrics(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    true_buckets = unit_price_buckets(y_true)
    predicted_buckets = unit_price_buckets(y_pred)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        true_buckets,
        predicted_buckets,
        labels=PRICE_BUCKET_LABELS,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            true_buckets,
            predicted_buckets,
            labels=PRICE_BUCKET_LABELS,
            average="weighted",
            zero_division=0,
        )
    )
    return {
        "bucket_accuracy": float(accuracy_score(true_buckets, predicted_buckets)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
    }


def unit_price_buckets(values: pd.Series | np.ndarray) -> np.ndarray:
    clean_values = np.maximum(np.asarray(values, dtype="float64"), 0.0)
    buckets = pd.cut(
        pd.Series(clean_values),
        bins=PRICE_BUCKET_BINS,
        labels=PRICE_BUCKET_LABELS,
        include_lowest=True,
    )
    return buckets.astype("string").fillna("UNKNOWN").to_numpy()


def evaluate_baselines(
    train: pd.DataFrame,
    test: pd.DataFrame,
    metric_price_floor: float = 10.0,
) -> dict[str, dict[str, float]]:
    baselines = {
        "historical_average": np.repeat(train["unit_price"].mean(), len(test)),
        "historical_median": np.repeat(train["unit_price"].median(), len(test)),
        "recent_12_month_average": np.repeat(recent_12_month_average(train), len(test)),
        "district_region_average": grouped_prediction(
            train,
            test,
            ["source_state", "district", "region", "unit_normalized", "item_family"],
            statistic="mean",
        ),
        "item_unit_median": grouped_prediction(
            train,
            test,
            ["source_agency", "agency_item_code", "unit_normalized"],
            statistic="median",
        ),
        "quantity_adjusted_item_median": grouped_prediction(
            train,
            test,
            ["source_agency", "agency_item_code", "unit_normalized", "quantity_bucket"],
            statistic="median",
        ),
    }
    return {
        name: regression_metrics(
            test["unit_price"],
            np.asarray(predictions, dtype="float64"),
            metric_price_floor=metric_price_floor,
        )
        for name, predictions in baselines.items()
    }


def compare_models_to_baselines(
    model_metrics_by_name: dict[str, dict[str, float]],
    baseline_metrics_by_name: dict[str, dict[str, float]],
) -> dict[str, Any]:
    return {
        "note": BASELINE_COMPARISON_NOTE,
        "models": {
            model_name: compare_model_to_baselines(
                model_metrics, baseline_metrics_by_name
            )
            for model_name, model_metrics in model_metrics_by_name.items()
        },
    }


def compare_model_to_baselines(
    model_metrics: dict[str, float],
    baseline_metrics_by_name: dict[str, dict[str, float]],
) -> dict[str, dict[str, dict[str, float | bool | str | None]]]:
    return {
        baseline_name: compare_metric_sets(model_metrics, baseline_metrics)
        for baseline_name, baseline_metrics in baseline_metrics_by_name.items()
    }


def compare_metric_sets(
    model_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
) -> dict[str, dict[str, float | bool | str | None]]:
    comparison: dict[str, dict[str, float | bool | str | None]] = {}
    for metric_name, model_value in model_metrics.items():
        if metric_name not in baseline_metrics:
            continue

        baseline_value = baseline_metrics[metric_name]
        if metric_name in LOWER_IS_BETTER_METRICS:
            absolute_improvement = baseline_value - model_value
            direction = "lower_is_better"
        elif metric_name in HIGHER_IS_BETTER_METRICS:
            absolute_improvement = model_value - baseline_value
            direction = "higher_is_better"
        else:
            continue

        relative_improvement_percent = None
        if baseline_value != 0:
            relative_improvement_percent = (
                absolute_improvement / abs(baseline_value)
            ) * 100

        comparison[metric_name] = {
            "model": model_value,
            "baseline": baseline_value,
            "direction": direction,
            "absolute_improvement": absolute_improvement,
            "relative_improvement_percent": relative_improvement_percent,
            "model_better": absolute_improvement > 0,
        }

    return comparison


def recent_12_month_average(train: pd.DataFrame) -> float:
    recent_start = train["effective_date"].max() - pd.DateOffset(months=12)
    recent = train[train["effective_date"].ge(recent_start)]
    if len(recent) >= 25:
        return float(recent["unit_price"].mean())
    return float(train["unit_price"].mean())


def grouped_prediction(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    statistic: str,
) -> np.ndarray:
    fallback = float(train["unit_price"].median())
    train_keys = composite_key(train, columns)
    test_keys = composite_key(test, columns)
    if statistic == "mean":
        mapping = (
            train.assign(_key=train_keys).groupby("_key")["unit_price"].mean().to_dict()
        )
    elif statistic == "median":
        mapping = (
            train.assign(_key=train_keys)
            .groupby("_key")["unit_price"]
            .median()
            .to_dict()
        )
    else:
        raise ValueError(f"Unsupported baseline statistic: {statistic}")
    return np.array([mapping.get(key, fallback) for key in test_keys], dtype="float64")


def compute_log_residual_interval(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    residuals = np.log1p(y_true) - np.log1p(np.maximum(y_pred, 0))
    low, high = np.quantile(residuals, [0.1, 0.9])
    return {
        "method": "test_log_residual_p10_p90",
        "low_log_residual": float(low),
        "high_log_residual": float(high),
    }


def confidence_hint(metrics: dict[str, float], train_rows: int) -> str:
    if (
        train_rows >= 50_000
        and metrics["floored_p50_absolute_percentage_error"] <= 0.25
        and metrics["floored_p90_absolute_percentage_error"] <= 1.25
        and metrics["floored_within_25_percent_accuracy"] >= 0.50
    ):
        return "High"
    if (
        train_rows >= 5_000
        and metrics["floored_p50_absolute_percentage_error"] <= 0.40
        and metrics["floored_within_25_percent_accuracy"] >= 0.35
    ):
        return "Medium"
    return "Low"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=as_jsonable)
        handle.write("\n")


def write_prediction_sample(
    path: Path, test: pd.DataFrame, predictions: np.ndarray
) -> None:
    sample = test[
        [
            "effective_date",
            "source_agency",
            "source_state",
            "district",
            "agency_item_code",
            "item_description_clean",
            "quantity",
            "unit_normalized",
            "unit_price",
        ]
    ].copy()
    sample["predicted_unit_price"] = predictions
    sample.head(1_000).to_csv(path, index=False)
