from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from prediction.features import (
    DEFAULT_MAX_UNIT_PRICE,
    DEFAULT_MIN_UNIT_PRICE,
    DEFAULT_PRICE_KINDS,
)


HIGH_PRICE_THRESHOLD = 100_000.0
DEFAULT_USABLE_ROWS_PATH = Path("prediction/artifacts/usable_training_rows.csv")
GUARDED_CANDIDATE_SUFFIX = "_guarded"
BEST_CANDIDATE_MODEL_NAMES = (
    "token_value_mobilization_percentage_xgboost_guarded",
    "mobilization_percentage_xgboost",
    "calibrated_direct_xgboost",
    "segmented_direct_xgboost",
    "direct_random_forest_leaf10_sqrt",
)


@dataclass(frozen=True)
class RandomForestModelConfig:
    n_estimators: int = 200
    min_samples_leaf: int = 10
    max_features: str = "sqrt"


@dataclass(frozen=True)
class XGBoostModelConfig:
    n_estimators: int = 300
    max_depth: int = 7
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.85
    objective: str = "reg:absoluteerror"
    tree_method: str = "hist"


@dataclass(frozen=True)
class ClassifierModelConfig:
    n_estimators: int = 200
    min_samples_leaf: int = 5
    class_weight: str = "balanced_subsample"


@dataclass(frozen=True)
class SegmentedModelConfig:
    min_segment_rows: int = 500


@dataclass(frozen=True)
class RoutedModelConfig:
    rare_item_max_history_count: int = 2
    min_route_rows: int = 500


@dataclass(frozen=True)
class TokenBidModelConfig:
    threshold: float = 1.0
    decision_probability: float = 0.4
    min_token_rows: int = 500
    classifier: ClassifierModelConfig = field(default_factory=ClassifierModelConfig)


@dataclass(frozen=True)
class MobilizationModelConfig:
    min_mobilization_rows: int = 500
    min_percent: float = 0.001
    max_percent: float = 0.35
    fallback_percent: float = 0.05


@dataclass(frozen=True)
class HighPriceGuardrailConfig:
    enabled: bool = True
    threshold: float = HIGH_PRICE_THRESHOLD
    low_probability: float = 0.25
    full_cap_probability: float = 0.08
    cap_multiplier: float = 1.25
    strict_cap_fraction: float = 0.75
    classifier: ClassifierModelConfig = field(default_factory=ClassifierModelConfig)


@dataclass(frozen=True)
class CandidateModelConfigs:
    direct_random_forest_leaf10_sqrt: RandomForestModelConfig = field(
        default_factory=RandomForestModelConfig
    )
    direct_xgboost: XGBoostModelConfig = field(default_factory=XGBoostModelConfig)
    calibrated_direct_xgboost: XGBoostModelConfig = field(
        default_factory=XGBoostModelConfig
    )
    segmented_direct_xgboost: XGBoostModelConfig = field(
        default_factory=XGBoostModelConfig
    )
    mobilization_percentage_xgboost: XGBoostModelConfig = field(
        default_factory=XGBoostModelConfig
    )
    token_value_mobilization_percentage_xgboost: XGBoostModelConfig = field(
        default_factory=XGBoostModelConfig
    )
    token_bid: TokenBidModelConfig = field(default_factory=TokenBidModelConfig)
    mobilization: MobilizationModelConfig = field(
        default_factory=MobilizationModelConfig
    )
    segmented: SegmentedModelConfig = field(default_factory=SegmentedModelConfig)
    routed: RoutedModelConfig = field(default_factory=RoutedModelConfig)
    high_price_guardrail: HighPriceGuardrailConfig = field(
        default_factory=HighPriceGuardrailConfig
    )


@dataclass(frozen=True)
class TrainingConfig:
    data_root: Path = Path("data/processed")
    output_dir: Path = Path("prediction/artifacts")
    agencies: tuple[str, ...] | None = None
    price_kinds: tuple[str, ...] = DEFAULT_PRICE_KINDS
    test_fraction: float = 0.2
    test_cutoff_date: str | None = None
    max_rows_per_file: int | None = None
    max_training_rows: int | None = None
    min_unit_price: float = DEFAULT_MIN_UNIT_PRICE
    max_unit_price: float = DEFAULT_MAX_UNIT_PRICE
    random_state: int = 42
    n_jobs: int = -1
    historical_time_folds: int = 5
    recent_history_days: int = 365
    similar_item_neighbors: int = 25
    similar_item_min_similarity: float = 0.18
    model_selection_metric: str = "floored_p90_absolute_percentage_error"
    metric_price_floor: float = 10.0
    candidate_model_names: tuple[str, ...] | None = BEST_CANDIDATE_MODEL_NAMES
    use_usable_rows_cache: bool = True
    usable_rows_path: Path | None = DEFAULT_USABLE_ROWS_PATH
    model_configs: CandidateModelConfigs = field(default_factory=CandidateModelConfigs)

    @property
    def rf_trees(self) -> int:
        return self.model_configs.direct_random_forest_leaf10_sqrt.n_estimators

    @property
    def rf_min_samples_leaf(self) -> int:
        return self.model_configs.high_price_guardrail.classifier.min_samples_leaf

    @property
    def gb_iterations(self) -> int:
        return self.model_configs.direct_xgboost.n_estimators

    @property
    def min_segment_rows(self) -> int:
        return self.model_configs.segmented.min_segment_rows

    @property
    def rare_item_max_history_count(self) -> int:
        return self.model_configs.routed.rare_item_max_history_count

    @property
    def include_high_price_guardrail(self) -> bool:
        return self.model_configs.high_price_guardrail.enabled

    @property
    def high_price_threshold(self) -> float:
        return self.model_configs.high_price_guardrail.threshold

    @property
    def high_price_guardrail_low_probability(self) -> float:
        return self.model_configs.high_price_guardrail.low_probability

    @property
    def high_price_guardrail_full_cap_probability(self) -> float:
        return self.model_configs.high_price_guardrail.full_cap_probability

    @property
    def high_price_guardrail_cap_multiplier(self) -> float:
        return self.model_configs.high_price_guardrail.cap_multiplier

    @property
    def high_price_guardrail_strict_cap_fraction(self) -> float:
        return self.model_configs.high_price_guardrail.strict_cap_fraction

    @property
    def xgboost_objective(self) -> str:
        return self.model_configs.direct_xgboost.objective

    @property
    def token_bid_threshold(self) -> float:
        return self.model_configs.token_bid.threshold

    @property
    def token_bid_decision_probability(self) -> float:
        return self.model_configs.token_bid.decision_probability


def with_model_config_overrides(
    config: TrainingConfig,
    *,
    rf_trees: int | None = None,
    rf_min_samples_leaf: int | None = None,
    gb_iterations: int | None = None,
    min_segment_rows: int | None = None,
    rare_item_max_history_count: int | None = None,
    xgboost_objective: str | None = None,
    token_bid_threshold: float | None = None,
    token_bid_decision_probability: float | None = None,
    include_high_price_guardrail: bool | None = None,
) -> TrainingConfig:
    models = config.model_configs
    rf_updates = _drop_none({"n_estimators": rf_trees})
    if rf_updates:
        models = replace(
            models,
            direct_random_forest_leaf10_sqrt=replace(
                models.direct_random_forest_leaf10_sqrt,
                **rf_updates,
            ),
        )
        models = _replace_classifier_configs(
            models,
            n_estimators=max(int(rf_trees), 100) if rf_trees is not None else None,
        )

    if rf_min_samples_leaf is not None:
        models = _replace_classifier_configs(
            models,
            min_samples_leaf=max(int(rf_min_samples_leaf), 5),
        )

    xgboost_updates = _drop_none(
        {
            "n_estimators": gb_iterations,
            "objective": xgboost_objective,
        }
    )
    if xgboost_updates:
        models = _replace_xgboost_configs(models, **xgboost_updates)

    if min_segment_rows is not None:
        models = replace(
            models,
            segmented=replace(models.segmented, min_segment_rows=min_segment_rows),
            routed=replace(models.routed, min_route_rows=min_segment_rows),
            mobilization=replace(
                models.mobilization, min_mobilization_rows=min_segment_rows
            ),
            token_bid=replace(models.token_bid, min_token_rows=min_segment_rows),
        )

    if rare_item_max_history_count is not None:
        models = replace(
            models,
            routed=replace(
                models.routed,
                rare_item_max_history_count=rare_item_max_history_count,
            ),
        )

    token_bid_updates = _drop_none(
        {
            "threshold": token_bid_threshold,
            "decision_probability": token_bid_decision_probability,
        }
    )
    if token_bid_updates:
        models = replace(
            models, token_bid=replace(models.token_bid, **token_bid_updates)
        )

    if include_high_price_guardrail is not None:
        models = replace(
            models,
            high_price_guardrail=replace(
                models.high_price_guardrail,
                enabled=include_high_price_guardrail,
            ),
        )

    return replace(config, model_configs=models)


def _replace_xgboost_configs(
    models: CandidateModelConfigs,
    **updates: Any,
) -> CandidateModelConfigs:
    return replace(
        models,
        direct_xgboost=replace(models.direct_xgboost, **updates),
        calibrated_direct_xgboost=replace(models.calibrated_direct_xgboost, **updates),
        segmented_direct_xgboost=replace(models.segmented_direct_xgboost, **updates),
        mobilization_percentage_xgboost=replace(
            models.mobilization_percentage_xgboost, **updates
        ),
        token_value_mobilization_percentage_xgboost=replace(
            models.token_value_mobilization_percentage_xgboost,
            **updates,
        ),
    )


def _replace_classifier_configs(
    models: CandidateModelConfigs,
    **updates: Any,
) -> CandidateModelConfigs:
    updates = _drop_none(updates)
    if not updates:
        return models
    return replace(
        models,
        token_bid=replace(
            models.token_bid,
            classifier=replace(models.token_bid.classifier, **updates),
        ),
        high_price_guardrail=replace(
            models.high_price_guardrail,
            classifier=replace(models.high_price_guardrail.classifier, **updates),
        ),
    )


def _drop_none(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


DEFAULT_CONFIG = TrainingConfig()
FAST_CANDIDATE_MODEL_NAMES = BEST_CANDIDATE_MODEL_NAMES
FAST_CONFIG = with_model_config_overrides(
    replace(
        DEFAULT_CONFIG,
        output_dir=Path("prediction/artifacts/fast"),
        max_rows_per_file=10_000,
        max_training_rows=5_000,
        historical_time_folds=2,
        similar_item_neighbors=10,
        candidate_model_names=FAST_CANDIDATE_MODEL_NAMES,
    ),
    rf_trees=40,
    rf_min_samples_leaf=3,
    gb_iterations=40,
    min_segment_rows=100,
    rare_item_max_history_count=2,
    include_high_price_guardrail=True,
)
