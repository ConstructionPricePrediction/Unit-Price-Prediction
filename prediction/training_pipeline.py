from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from prediction.evaluation import (
    compare_models_to_baselines,
    compute_log_residual_interval,
    confidence_hint,
    evaluate_baselines,
    model_selection_score,
    price_bucket_metrics,
    regression_metrics,
    write_json,
    write_prediction_sample,
)
from prediction.features import (
    AUXILIARY_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    HISTORICAL_FEATURE_SPECS,
    HISTORICAL_NUMERIC_FEATURES,
    ITEM_CONTEXT_EMBEDDING_COMPONENTS,
    ITEM_CONTEXT_TEXT_FEATURES,
    ITEM_CONTEXT_TFIDF_MAX_FEATURES,
    ITEM_ROUTE_LABELS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    SIMILAR_ITEM_PRICE_FEATURES,
    all_model_features,
    build_feature_matrices,
    chronological_train_test_split,
    format_date_range,
    load_training_frame,
)
from prediction.ml_model import (
    HighPriceGuardedRegressor,
    UnitPriceModelBundle,
    candidate_models,
    item_route_counts,
    train_high_price_classifier,
)
from prediction.training_config import (
    DEFAULT_CONFIG,
    GUARDED_CANDIDATE_SUFFIX,
    TrainingConfig,
)


def train_unit_price_model(config: TrainingConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    prepared, training_data_status = load_training_frame(config)
    usable_rows_before_limit = int(training_data_status["usable_rows_before_limit"])
    if len(prepared) < 50:
        raise ValueError(
            f"Only {len(prepared)} usable rows after filtering. "
            "Try more agencies, more rows, or additional price kinds."
        )

    train, test = chronological_train_test_split(
        prepared,
        test_fraction=config.test_fraction,
        cutoff_date=config.test_cutoff_date,
    )

    historical_store, X_train, X_test = build_feature_matrices(config, train, test)
    y_train = train["unit_price"].astype("float64")
    y_test = test["unit_price"].astype("float64")
    item_router_metadata = {
        "labels": list(ITEM_ROUTE_LABELS),
        "rare_item_max_history_count": config.rare_item_max_history_count,
        "train_route_counts": item_route_counts(
            X_train,
            rare_item_max_history_count=config.rare_item_max_history_count,
        ),
        "test_route_counts": item_route_counts(
            X_test,
            rare_item_max_history_count=config.rare_item_max_history_count,
        ),
    }

    baseline_metrics = evaluate_baselines(
        train,
        test,
        metric_price_floor=config.metric_price_floor,
    )
    high_price_classifier, high_price_classifier_metrics = train_high_price_classifier(
        config,
        X_train,
        y_train,
        X_test,
        y_test,
    )
    model_results, skipped_models = train_models(
        config,
        X_train,
        y_train,
        X_test,
        y_test,
        high_price_classifier=high_price_classifier,
    )
    if not model_results:
        raise RuntimeError("No ML models trained successfully.")

    best_name = min(
        model_results,
        key=lambda name: model_selection_score(
            model_results[name]["metrics"],
            selection_metric=config.model_selection_metric,
        ),
    )
    best_model = model_results[best_name]["model"]
    best_predictions = model_results[best_name]["predictions"]
    interval = compute_log_residual_interval(y_test.to_numpy(), best_predictions)
    model_features = all_model_features()
    model_bundle = UnitPriceModelBundle(
        model=best_model,
        historical_store=historical_store,
        model_features=model_features,
        best_model_name=best_name,
    )

    joblib.dump(model_bundle, config.output_dir / "unit_price_model.joblib")

    model_metrics = {
        name: result["metrics"]
        for name, result in sorted(
            model_results.items(),
            key=lambda item: model_selection_score(
                item[1]["metrics"],
                selection_metric=config.model_selection_metric,
            ),
        )
    }
    price_bucket_metrics_by_model = {
        name: result["price_bucket_metrics"]
        for name, result in sorted(
            model_results.items(),
            key=lambda item: model_selection_score(
                item[1]["metrics"],
                selection_metric=config.model_selection_metric,
            ),
        )
    }

    metrics = {
        "target": "unit_price",
        "split_strategy": "chronological_holdout",
        "best_model": best_name,
        "baseline_metrics": baseline_metrics,
        "model_metrics": model_metrics,
        "model_selection": {
            "metric": config.model_selection_metric,
            "scores": {
                name: model_selection_score(
                    result["metrics"],
                    selection_metric=config.model_selection_metric,
                )
                for name, result in sorted(
                    model_results.items(),
                    key=lambda item: model_selection_score(
                        item[1]["metrics"],
                        selection_metric=config.model_selection_metric,
                    ),
                )
            },
        },
        "model_baseline_comparison": compare_models_to_baselines(
            model_metrics, baseline_metrics
        ),
        "price_bucket_metrics": price_bucket_metrics_by_model,
        "high_price_classifier_metrics": high_price_classifier_metrics,
        "item_router": item_router_metadata,
        "training_data": training_data_status,
        "skipped_models": skipped_models,
    }

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(config.data_root),
        "agencies": list(config.agencies) if config.agencies else "all",
        "price_kinds": list(config.price_kinds),
        "test_fraction": config.test_fraction,
        "test_cutoff_date": config.test_cutoff_date,
        "max_rows_per_file": config.max_rows_per_file,
        "max_training_rows": config.max_training_rows,
        "use_usable_rows_cache": config.use_usable_rows_cache,
        "usable_rows_path": str(config.usable_rows_path)
        if config.usable_rows_path
        else None,
        "min_unit_price": config.min_unit_price,
        "max_unit_price": config.max_unit_price,
        "loaded_rows": int(training_data_status["loaded_rows"]),
        "usable_rows_before_limit": usable_rows_before_limit,
        "usable_rows": len(prepared),
        "training_data": training_data_status,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_date_range": format_date_range(train),
        "test_date_range": format_date_range(test),
        "features": model_features,
        "base_features": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES + HISTORICAL_NUMERIC_FEATURES,
        "base_numeric_features": NUMERIC_FEATURES,
        "auxiliary_numeric_features": AUXILIARY_NUMERIC_FEATURES,
        "historical_numeric_features": HISTORICAL_NUMERIC_FEATURES,
        "similar_item_price_features": SIMILAR_ITEM_PRICE_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "item_context_embedding": {
            "source_features": list(ITEM_CONTEXT_TEXT_FEATURES),
            "components": ITEM_CONTEXT_EMBEDDING_COMPONENTS,
            "tfidf_max_features": ITEM_CONTEXT_TFIDF_MAX_FEATURES,
            "ngram_range": [1, 2],
            "stop_words": "english",
        },
        "similar_item_price_lookup": {
            "source_features": list(ITEM_CONTEXT_TEXT_FEATURES),
            "neighbors": config.similar_item_neighbors,
            "min_similarity": config.similar_item_min_similarity,
            "vectorizer": "char_wb_tfidf_3_5_grams",
        },
        "historical_feature_specs": {
            spec.name: list(spec.columns) for spec in HISTORICAL_FEATURE_SPECS
        },
        "recent_history_days": config.recent_history_days,
        "historical_time_folds": config.historical_time_folds,
        "rare_item_max_history_count": config.rare_item_max_history_count,
        "item_router": item_router_metadata,
        "candidate_model_names": (
            list(config.candidate_model_names)
            if config.candidate_model_names
            else "all"
        ),
        "model_configs": asdict(config.model_configs),
        "model_selection_metric": config.model_selection_metric,
        "metric_price_floor": config.metric_price_floor,
        "xgboost_objective": config.xgboost_objective,
        "token_bid_route": {
            "enabled": True,
            "threshold": config.token_bid_threshold,
            "decision_probability": config.token_bid_decision_probability,
        },
        "mobilization_percentage_model": {
            "project_total_cost_feature": "project_total_cost",
            "target": "mobilization_line_amount / project_total_cost",
            "prediction_requires": "estimated_total_project_cost for future mobilization requests",
        },
        "high_price_guardrail": {
            "enabled": config.include_high_price_guardrail,
            "threshold": config.high_price_threshold,
            "low_probability": config.high_price_guardrail_low_probability,
            "full_cap_probability": config.high_price_guardrail_full_cap_probability,
            "cap_multiplier": config.high_price_guardrail_cap_multiplier,
            "strict_cap_fraction": config.high_price_guardrail_strict_cap_fraction,
            "classifier_trained": high_price_classifier is not None,
        },
        "prediction_interval": interval,
        "confidence_hint": confidence_hint(
            model_results[best_name]["metrics"], len(train)
        ),
    }

    write_json(config.output_dir / "metrics.json", metrics)
    write_json(config.output_dir / "metadata.json", metadata)
    write_prediction_sample(
        config.output_dir / "test_predictions_sample.csv", test, best_predictions
    )

    print(f"Training data source: {training_data_status['source']}")
    print(f"Loaded rows: {metadata['loaded_rows']:,}")
    print(f"Usable rows: {len(prepared):,}")
    print(
        "Train/test dates: "
        f"{metadata['train_date_range']['min']}..{metadata['train_date_range']['max']} / "
        f"{metadata['test_date_range']['min']}..{metadata['test_date_range']['max']}"
    )
    print(f"Best model: {best_name}")
    print("Best model regression metrics:")
    print(json.dumps(metrics["model_metrics"][best_name], indent=2))
    print("Best model price-bucket metrics:")
    print(json.dumps(metrics["price_bucket_metrics"][best_name], indent=2))
    print(f"Artifacts written to {config.output_dir}")
    return {"metrics": metrics, "metadata": metadata}


def train_models(
    config: TrainingConfig,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    high_price_classifier: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    models, skipped = candidate_models(config)
    results: dict[str, dict[str, Any]] = {}
    requested_result_names = list(dict.fromkeys(config.candidate_model_names or ()))
    requested_result_set = set(requested_result_names)

    for name, estimator in models.items():
        model = clone(estimator)
        try:
            print(f"Training candidate: {name}", flush=True)
            model.fit(X_train, y_train)
            predictions = np.maximum(model.predict(X_test), 0.0)
            results[name] = {
                "model": model,
                "predictions": predictions,
                "metrics": regression_metrics(
                    y_test,
                    predictions,
                    metric_price_floor=config.metric_price_floor,
                ),
                "price_bucket_metrics": price_bucket_metrics(y_test, predictions),
            }
            guardrail_config = config.model_configs.high_price_guardrail
            if guardrail_config.enabled and high_price_classifier is not None:
                guarded_name = f"{name}{GUARDED_CANDIDATE_SUFFIX}"
                should_evaluate_guarded = (
                    not requested_result_set or guarded_name in requested_result_set
                )
            else:
                should_evaluate_guarded = False

            if should_evaluate_guarded:
                guarded_model = HighPriceGuardedRegressor(
                    regressor=model,
                    classifier=high_price_classifier,
                    threshold=guardrail_config.threshold,
                    low_probability=guardrail_config.low_probability,
                    full_cap_probability=guardrail_config.full_cap_probability,
                    cap_multiplier=guardrail_config.cap_multiplier,
                    strict_cap_fraction=guardrail_config.strict_cap_fraction,
                )
                guarded_predictions = np.maximum(guarded_model.predict(X_test), 0.0)
                results[guarded_name] = {
                    "model": guarded_model,
                    "predictions": guarded_predictions,
                    "metrics": regression_metrics(
                        y_test,
                        guarded_predictions,
                        metric_price_floor=config.metric_price_floor,
                    ),
                    "price_bucket_metrics": price_bucket_metrics(
                        y_test, guarded_predictions
                    ),
                }
            print(
                f"Finished {name}: MAE={results[name]['metrics']['mae']:.2f}, "
                f"R2={results[name]['metrics']['r2']:.3f}",
                flush=True,
            )
        except Exception as exc:
            skipped[name] = f"{type(exc).__name__}: {exc}"
            print(f"Skipped {name}: {skipped[name]}", flush=True)

    if requested_result_names:
        missing_results = [
            name for name in requested_result_names if name not in results
        ]
        if missing_results:
            skipped["requested_candidate_results"] = (
                "Requested candidate result(s) not trained: "
                + ", ".join(missing_results)
            )
        results = {
            name: results[name] for name in requested_result_names if name in results
        }

    return results, skipped
