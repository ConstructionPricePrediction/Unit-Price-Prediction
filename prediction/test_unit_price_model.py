from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from prediction.features import (
    chronological_train_test_split,
    format_date_range,
    load_training_frame,
)
from prediction.evaluation import (
    BASELINE_COMPARISON_NOTE,
    compare_model_to_baselines,
    evaluate_baselines,
    price_bucket_metrics,
    regression_metrics,
    write_json,
    write_prediction_sample,
)
from prediction.training_config import (
    DEFAULT_CONFIG,
    TrainingConfig,
    with_model_config_overrides,
)


MODEL_PATH = Path("prediction/artifacts/unit_price_model.joblib")
METADATA_PATH = Path("prediction/artifacts/metadata.json")
METRICS_PATH = Path("prediction/artifacts/model_test_metrics.json")
PREDICTIONS_SAMPLE_PATH = Path("prediction/artifacts/model_test_predictions_sample.csv")


def main() -> None:
    report = evaluate_trained_model()
    print(json.dumps(report, indent=2))


def evaluate_trained_model(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    metrics_path: Path = METRICS_PATH,
    predictions_sample_path: Path = PREDICTIONS_SAMPLE_PATH,
) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}. Train the model first."
        )

    metadata = load_metadata(metadata_path)
    config = config_from_metadata(metadata, metrics_path.parent)
    model = joblib.load(model_path)

    prepared, _ = load_training_frame(config)
    train, test = chronological_train_test_split(
        prepared,
        test_fraction=config.test_fraction,
        cutoff_date=config.test_cutoff_date,
    )

    y_test = test["unit_price"].astype("float64")
    predictions = np.maximum(model.predict(test), 0.0)
    model_metrics = regression_metrics(
        y_test,
        predictions,
        metric_price_floor=config.metric_price_floor,
    )
    baseline_metrics = evaluate_baselines(
        train,
        test,
        metric_price_floor=config.metric_price_floor,
    )
    report = {
        "target": "unit_price",
        "test_rows": len(test),
        "test_date_range": format_date_range(test),
        "regression_metrics": model_metrics,
        "price_bucket_metrics": price_bucket_metrics(y_test, predictions),
        "price_bucket_note": (
            "Precision, recall, accuracy, and F1 are calculated on unit-price magnitude buckets "
            "because unit_price is a continuous regression target."
        ),
        "baseline_metrics": baseline_metrics,
        "model_baseline_comparison": {
            "note": BASELINE_COMPARISON_NOTE,
            "baselines": compare_model_to_baselines(model_metrics, baseline_metrics),
        },
    }

    write_json(metrics_path, report)
    write_prediction_sample(predictions_sample_path, test, predictions)
    return report


def load_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def config_from_metadata(metadata: dict[str, Any], output_dir: Path) -> TrainingConfig:
    agencies = metadata.get("agencies", DEFAULT_CONFIG.agencies)
    if agencies == "all":
        agencies = None
    elif agencies is not None:
        agencies = tuple(agencies)

    config = TrainingConfig(
        data_root=Path(metadata.get("data_root", DEFAULT_CONFIG.data_root)),
        output_dir=output_dir,
        agencies=agencies,
        price_kinds=tuple(metadata.get("price_kinds", DEFAULT_CONFIG.price_kinds)),
        test_fraction=float(
            metadata.get("test_fraction", DEFAULT_CONFIG.test_fraction)
        ),
        test_cutoff_date=metadata.get(
            "test_cutoff_date", DEFAULT_CONFIG.test_cutoff_date
        ),
        max_rows_per_file=metadata.get(
            "max_rows_per_file", DEFAULT_CONFIG.max_rows_per_file
        ),
        max_training_rows=metadata.get(
            "max_training_rows", DEFAULT_CONFIG.max_training_rows
        ),
        use_usable_rows_cache=bool(
            metadata.get("use_usable_rows_cache", DEFAULT_CONFIG.use_usable_rows_cache)
        ),
        usable_rows_path=(
            Path(metadata["usable_rows_path"])
            if metadata.get("usable_rows_path")
            else DEFAULT_CONFIG.usable_rows_path
        ),
        min_unit_price=float(
            metadata.get("min_unit_price", DEFAULT_CONFIG.min_unit_price)
        ),
        max_unit_price=float(
            metadata.get("max_unit_price", DEFAULT_CONFIG.max_unit_price)
        ),
        historical_time_folds=int(
            metadata.get("historical_time_folds", DEFAULT_CONFIG.historical_time_folds)
        ),
        recent_history_days=int(
            metadata.get("recent_history_days", DEFAULT_CONFIG.recent_history_days)
        ),
        metric_price_floor=float(
            metadata.get("metric_price_floor", DEFAULT_CONFIG.metric_price_floor)
        ),
    )
    return with_model_config_overrides(
        config,
        rare_item_max_history_count=int(
            metadata.get(
                "rare_item_max_history_count",
                DEFAULT_CONFIG.rare_item_max_history_count,
            )
        ),
    )


if __name__ == "__main__":
    main()
