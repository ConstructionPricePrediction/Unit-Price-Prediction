from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from prediction.features import (
    HISTORICAL_BASELINE_COUNT_FEATURE,
    HISTORICAL_BASELINE_FEATURE,
    HistoricalFeatureStore,
    ITEM_ROUTE_LABELS,
    LUMP_SUM_SEGMENT_FEATURE,
    make_preprocessor,
)
from prediction.training_config import (
    GUARDED_CANDIDATE_SUFFIX,
    HIGH_PRICE_THRESHOLD,
    CandidateModelConfigs,
    ClassifierModelConfig,
    RandomForestModelConfig,
    XGBoostModelConfig,
)


@dataclass
class UnitPriceModelBundle:
    model: Any
    historical_store: HistoricalFeatureStore
    model_features: list[str]
    best_model_name: str

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        features = self.historical_store.transform(frame)
        return self.model.predict(features[self.model_features])


class ResidualRatioRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self, regressor: Any, baseline_feature: str = HISTORICAL_BASELINE_FEATURE
    ) -> None:
        self.regressor = regressor
        self.baseline_feature = baseline_feature

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray
    ) -> "ResidualRatioRegressor":
        y_array = np.asarray(y, dtype="float64")
        baseline = self._baseline(X)
        residual_target = np.log1p(y_array) - np.log1p(baseline)
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X, residual_target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        baseline = self._baseline(X)
        residual = np.asarray(self.regressor_.predict(X), dtype="float64")
        log_prediction = np.log1p(baseline) + residual
        return np.maximum(np.expm1(log_prediction), 0.0)

    def _baseline(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(np.asarray(X[self.baseline_feature], dtype="float64"), 0.0)


class BlendedResidualRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        regressor: Any,
        baseline_feature: str = HISTORICAL_BASELINE_FEATURE,
        count_feature: str = HISTORICAL_BASELINE_COUNT_FEATURE,
        max_history_weight: float = 0.65,
        history_count_saturation: float = 50.0,
    ) -> None:
        self.regressor = regressor
        self.baseline_feature = baseline_feature
        self.count_feature = count_feature
        self.max_history_weight = max_history_weight
        self.history_count_saturation = history_count_saturation

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray
    ) -> "BlendedResidualRegressor":
        self.residual_model_ = ResidualRatioRegressor(
            regressor=clone(self.regressor),
            baseline_feature=self.baseline_feature,
        )
        self.residual_model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        model_prediction = self.residual_model_.predict(X)
        baseline = np.maximum(
            np.asarray(X[self.baseline_feature], dtype="float64"), 0.0
        )
        counts = np.maximum(np.asarray(X[self.count_feature], dtype="float64"), 0.0)
        saturation = max(float(self.history_count_saturation), 1.0)
        history_weight = np.log1p(counts) / np.log1p(saturation)
        history_weight = np.clip(history_weight, 0.0, float(self.max_history_weight))
        prediction = (history_weight * baseline) + (
            (1.0 - history_weight) * model_prediction
        )
        return np.maximum(prediction, 0.0)


class SegmentedRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        default_regressor: Any,
        segment_regressor: Any,
        segment_feature: str = LUMP_SUM_SEGMENT_FEATURE,
        min_segment_rows: int = 500,
    ) -> None:
        self.default_regressor = default_regressor
        self.segment_regressor = segment_regressor
        self.segment_feature = segment_feature
        self.min_segment_rows = min_segment_rows

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "SegmentedRegressor":
        y_series = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        segment_mask = self._segment_mask(X)
        default_mask = ~segment_mask

        if int(default_mask.sum()) >= self.min_segment_rows:
            self.default_model_ = clone(self.default_regressor).fit(
                X.loc[default_mask], y_series.loc[default_mask]
            )
        else:
            self.default_model_ = clone(self.default_regressor).fit(X, y_series)

        self.has_segment_model_ = int(segment_mask.sum()) >= self.min_segment_rows
        if self.has_segment_model_:
            self.segment_model_ = clone(self.segment_regressor).fit(
                X.loc[segment_mask], y_series.loc[segment_mask]
            )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = np.asarray(self.default_model_.predict(X), dtype="float64")
        segment_mask = self._segment_mask(X)
        if self.has_segment_model_ and segment_mask.any():
            predictions[segment_mask] = self.segment_model_.predict(X.loc[segment_mask])
        return np.maximum(predictions, 0.0)

    def _segment_mask(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(X[self.segment_feature], dtype="float64") >= 0.5


def item_route_labels(
    X: pd.DataFrame,
    rare_item_max_history_count: int = 2,
) -> pd.Series:
    routes = pd.Series("normal", index=X.index, dtype="string")

    if HISTORICAL_BASELINE_COUNT_FEATURE in X.columns:
        history_count = np.asarray(
            X[HISTORICAL_BASELINE_COUNT_FEATURE], dtype="float64"
        )
    else:
        history_count = np.repeat(np.inf, len(X))

    routes = routes.mask(
        history_count <= float(rare_item_max_history_count),
        "rare_item",
    )
    if "is_lump_sum" in X.columns:
        routes = routes.mask(
            np.asarray(X["is_lump_sum"], dtype="float64") >= 0.5,
            "ls",
        )
    if "item_has_mobilization" in X.columns:
        routes = routes.mask(
            np.asarray(X["item_has_mobilization"], dtype="float64") >= 0.5,
            "mobilization",
        )
    return routes


def item_route_counts(
    X: pd.DataFrame,
    rare_item_max_history_count: int = 2,
) -> dict[str, int]:
    routes = item_route_labels(
        X, rare_item_max_history_count=rare_item_max_history_count
    )
    counts = routes.value_counts().to_dict()
    return {route: int(counts.get(route, 0)) for route in ITEM_ROUTE_LABELS}


class RoutedItemRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        normal_regressor: Any,
        fallback_regressor: Any,
        special_regressor: Any | None = None,
        rare_item_max_history_count: int = 2,
        min_route_rows: int = 500,
        route_labels: tuple[str, ...] = ITEM_ROUTE_LABELS,
    ) -> None:
        self.normal_regressor = normal_regressor
        self.fallback_regressor = fallback_regressor
        self.special_regressor = special_regressor
        self.rare_item_max_history_count = rare_item_max_history_count
        self.min_route_rows = min_route_rows
        self.route_labels = route_labels

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RoutedItemRegressor":
        y_series = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        routes = item_route_labels(
            X,
            rare_item_max_history_count=self.rare_item_max_history_count,
        )
        self.route_training_rows_ = item_route_counts(
            X,
            rare_item_max_history_count=self.rare_item_max_history_count,
        )
        self.global_model_ = clone(self.fallback_regressor).fit(X, y_series)
        self.route_models_: dict[str, Any] = {}

        for route in self.route_labels:
            mask = routes.eq(route).to_numpy()
            if int(mask.sum()) < int(self.min_route_rows):
                continue

            regressor = (
                self.normal_regressor
                if route == "normal"
                else self._special_regressor()
            )
            self.route_models_[route] = clone(regressor).fit(
                X.loc[mask], y_series.loc[mask]
            )

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = np.asarray(self.global_model_.predict(X), dtype="float64")
        routes = item_route_labels(
            X,
            rare_item_max_history_count=self.rare_item_max_history_count,
        )
        for route, model in getattr(self, "route_models_", {}).items():
            mask = routes.eq(route).to_numpy()
            if mask.any():
                predictions[mask] = model.predict(X.loc[mask])
        return np.maximum(predictions, 0.0)

    def _special_regressor(self) -> Any:
        if self.special_regressor is not None:
            return self.special_regressor
        return self.fallback_regressor


class TokenBidRoutedRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        base_regressor: Any,
        classifier: Any,
        token_value_classifier: Any | None = None,
        token_threshold: float = 1.0,
        decision_probability: float = 0.5,
        min_token_rows: int = 200,
    ) -> None:
        self.base_regressor = base_regressor
        self.classifier = classifier
        self.token_value_classifier = token_value_classifier
        self.token_threshold = token_threshold
        self.decision_probability = decision_probability
        self.min_token_rows = min_token_rows

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray
    ) -> "TokenBidRoutedRegressor":
        y_array = np.asarray(y, dtype="float64")
        self.base_model_ = clone(self.base_regressor).fit(X, y_array)

        token_mask = y_array <= float(self.token_threshold)
        self.token_enabled_ = False
        self.token_fill_value_ = float(self.token_threshold)
        if (
            int(token_mask.sum()) >= int(self.min_token_rows)
            and token_mask.any()
            and (~token_mask).any()
        ):
            self.classifier_ = clone(self.classifier).fit(X, token_mask.astype(int))
            self.token_fill_value_ = float(np.median(y_array[token_mask]))
            self.token_enabled_ = True
            token_values = np.rint(
                np.clip(y_array[token_mask], 0.0, float(self.token_threshold)) * 100
            ).astype(int)
            self.token_value_model_enabled_ = (
                self.token_value_classifier is not None
                and len(np.unique(token_values)) >= 2
            )
            if self.token_value_model_enabled_:
                self.token_value_model_ = clone(self.token_value_classifier).fit(
                    X.loc[token_mask],
                    token_values,
                )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = np.asarray(self.base_model_.predict(X), dtype="float64")
        if getattr(self, "token_enabled_", False):
            probabilities = self.classifier_.predict_proba(X)[:, 1]
            is_token = probabilities >= float(self.decision_probability)
            if getattr(self, "token_value_model_enabled_", False) and is_token.any():
                token_predictions = (
                    np.asarray(
                        self.token_value_model_.predict(X.loc[is_token]),
                        dtype="float64",
                    )
                    / 100.0
                )
                predictions[is_token] = np.clip(
                    token_predictions, 0.0, float(self.token_threshold)
                )
            else:
                predictions[is_token] = self.token_fill_value_
        return np.maximum(predictions, 0.0)


class MobilizationPercentageRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        base_regressor: Any,
        percentage_regressor: Any,
        total_cost_feature: str = "project_total_cost",
        quantity_feature: str = "quantity",
        mobilization_feature: str = "item_has_mobilization",
        min_mobilization_rows: int = 500,
        min_percent: float = 0.001,
        max_percent: float = 0.35,
        fallback_percent: float = 0.05,
    ) -> None:
        self.base_regressor = base_regressor
        self.percentage_regressor = percentage_regressor
        self.total_cost_feature = total_cost_feature
        self.quantity_feature = quantity_feature
        self.mobilization_feature = mobilization_feature
        self.min_mobilization_rows = min_mobilization_rows
        self.min_percent = min_percent
        self.max_percent = max_percent
        self.fallback_percent = fallback_percent

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray
    ) -> "MobilizationPercentageRegressor":
        y_array = np.asarray(y, dtype="float64")
        self.base_model_ = clone(self.base_regressor).fit(X, y_array)

        mask = self._usable_mobilization_mask(X, y_array)
        ratios = self._mobilization_ratios(X, y_array)
        valid_ratios = ratios[mask]
        self.global_percent_ = (
            float(np.median(valid_ratios))
            if len(valid_ratios)
            else float(self.fallback_percent)
        )
        self.global_percent_ = float(
            np.clip(self.global_percent_, self.min_percent, self.max_percent)
        )
        self.has_percentage_model_ = int(mask.sum()) >= int(self.min_mobilization_rows)
        self.mobilization_training_rows_ = int(mask.sum())

        if self.has_percentage_model_:
            self.percent_model_ = clone(self.percentage_regressor).fit(
                X.loc[mask],
                np.log1p(valid_ratios),
            )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = np.asarray(self.base_model_.predict(X), dtype="float64")
        mask = self._prediction_mask(X)
        if not mask.any():
            return np.maximum(predictions, 0.0)

        if getattr(self, "has_percentage_model_", False):
            percent = np.expm1(
                np.asarray(self.percent_model_.predict(X.loc[mask]), dtype="float64")
            )
        else:
            percent = np.repeat(
                getattr(self, "global_percent_", self.fallback_percent), int(mask.sum())
            )
        percent = np.clip(percent, float(self.min_percent), float(self.max_percent))

        total_cost = np.asarray(X.loc[mask, self.total_cost_feature], dtype="float64")
        quantity = np.asarray(X.loc[mask, self.quantity_feature], dtype="float64")
        predictions[mask] = (percent * total_cost) / np.maximum(quantity, 1.0)
        return np.maximum(predictions, 0.0)

    def _usable_mobilization_mask(
        self, X: pd.DataFrame, y_array: np.ndarray
    ) -> np.ndarray:
        mask = self._prediction_mask(X)
        ratios = self._mobilization_ratios(X, y_array)
        return mask & np.isfinite(ratios) & (ratios > 0)

    def _prediction_mask(self, X: pd.DataFrame) -> np.ndarray:
        if (
            self.total_cost_feature not in X.columns
            or self.quantity_feature not in X.columns
        ):
            return np.zeros(len(X), dtype=bool)
        total_cost = np.asarray(X[self.total_cost_feature], dtype="float64")
        quantity = np.asarray(X[self.quantity_feature], dtype="float64")
        if self.mobilization_feature in X.columns:
            mobilization = (
                np.asarray(X[self.mobilization_feature], dtype="float64") >= 0.5
            )
        else:
            mobilization = np.zeros(len(X), dtype=bool)
        return (
            mobilization
            & np.isfinite(total_cost)
            & (total_cost > 0)
            & np.isfinite(quantity)
            & (quantity > 0)
        )

    def _mobilization_ratios(self, X: pd.DataFrame, y_array: np.ndarray) -> np.ndarray:
        total_cost = np.asarray(X[self.total_cost_feature], dtype="float64")
        quantity = np.asarray(X[self.quantity_feature], dtype="float64")
        line_amount = np.maximum(y_array, 0.0) * np.maximum(quantity, 1.0)
        ratio = np.divide(
            line_amount,
            total_cost,
            out=np.full(len(X), np.nan, dtype="float64"),
            where=np.isfinite(total_cost) & (total_cost > 0),
        )
        ratio = np.where(np.isfinite(ratio), ratio, np.nan)
        return np.clip(ratio, float(self.min_percent), float(self.max_percent))


class PostHocLogCalibratedRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        regressor: Any,
        calibration_columns: tuple[str, ...] = (
            "hist_item_unit_seen",
            "hist_item_unit_count",
            "hist_item_unit_cv",
            "hist_item_unit_spread",
            "hist_item_unit_recent_to_all_median",
            "hist_similar_item_price_max_similarity",
            "is_lump_sum",
            "is_each_unit",
            "log_quantity",
        ),
        alpha: float = 1.0,
    ) -> None:
        self.regressor = regressor
        self.calibration_columns = calibration_columns
        self.alpha = alpha

    def fit(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray
    ) -> "PostHocLogCalibratedRegressor":
        self.regressor_ = clone(self.regressor).fit(X, y)
        base_predictions = np.maximum(
            np.asarray(self.regressor_.predict(X), dtype="float64"), 0.0
        )
        self.calibrator_ = Ridge(alpha=float(self.alpha))
        self.active_columns_ = [
            column for column in self.calibration_columns if column in X.columns
        ]
        self.calibrator_.fit(
            self._calibration_matrix(X, base_predictions),
            np.log1p(np.asarray(y, dtype="float64")),
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base_predictions = np.maximum(
            np.asarray(self.regressor_.predict(X), dtype="float64"), 0.0
        )
        calibrated = np.expm1(
            self.calibrator_.predict(self._calibration_matrix(X, base_predictions))
        )
        return np.maximum(calibrated, 0.0)

    def _calibration_matrix(
        self, X: pd.DataFrame, base_predictions: np.ndarray
    ) -> np.ndarray:
        columns = [np.log1p(base_predictions)]
        for column in getattr(self, "active_columns_", []):
            values = np.asarray(X[column], dtype="float64")
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            columns.append(values)
        return np.vstack(columns).T


class HighPriceGuardedRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        regressor: Any,
        classifier: Any,
        threshold: float = HIGH_PRICE_THRESHOLD,
        low_probability: float = 0.25,
        full_cap_probability: float = 0.08,
        cap_multiplier: float = 1.25,
        strict_cap_fraction: float = 0.75,
    ) -> None:
        self.regressor = regressor
        self.classifier = classifier
        self.threshold = threshold
        self.low_probability = low_probability
        self.full_cap_probability = full_cap_probability
        self.cap_multiplier = cap_multiplier
        self.strict_cap_fraction = strict_cap_fraction

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw_predictions = np.maximum(
            np.asarray(self.regressor.predict(X), dtype="float64"), 0.0
        )
        probabilities = high_price_probabilities(self.classifier, X)
        ceilings = self._soft_ceilings(X)
        strict_ceiling = max(
            float(self.threshold) * float(self.strict_cap_fraction), 0.0
        )

        guarded = raw_predictions.copy()
        high_prediction = raw_predictions >= float(self.threshold)
        if not high_prediction.any():
            return guarded

        full_cap = high_prediction & (probabilities <= float(self.full_cap_probability))
        guarded[full_cap] = np.minimum(
            guarded[full_cap], np.minimum(ceilings[full_cap], strict_ceiling)
        )

        soft_cap = (
            high_prediction & ~full_cap & (probabilities < float(self.low_probability))
        )
        if soft_cap.any():
            denominator = max(
                float(self.low_probability) - float(self.full_cap_probability), 1e-9
            )
            cap_weight = (
                float(self.low_probability) - probabilities[soft_cap]
            ) / denominator
            cap_weight = np.clip(cap_weight, 0.0, 1.0)
            capped = np.minimum(raw_predictions[soft_cap], ceilings[soft_cap])
            guarded[soft_cap] = ((1.0 - cap_weight) * raw_predictions[soft_cap]) + (
                cap_weight * capped
            )

        return np.maximum(guarded, 0.0)

    def _soft_ceilings(self, X: pd.DataFrame) -> np.ndarray:
        candidate_columns = [
            "hist_item_unit_q90",
            "hist_quantity_item_unit_q90",
            "hist_district_item_unit_q90",
            "hist_state_family_unit_q90",
            "hist_district_family_unit_q90",
            "hist_recent_item_unit_q90",
            "hist_similar_item_price_q75",
            "hist_item_unit_median",
        ]
        values = []
        for column in candidate_columns:
            if column in X.columns:
                values.append(np.maximum(np.asarray(X[column], dtype="float64"), 0.0))
        if not values:
            return np.repeat(float(self.threshold), len(X))
        stacked = np.vstack(values)
        historical_ceiling = np.nanmax(stacked, axis=0) * float(self.cap_multiplier)
        return np.maximum(
            historical_ceiling, float(self.threshold) * float(self.strict_cap_fraction)
        )


def make_regression_pipeline(regressor) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("regressor", regressor),
        ]
    )


def wrap_regressor(regressor) -> TransformedTargetRegressor:
    pipeline = make_regression_pipeline(regressor)
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def model_configs(config: Any) -> CandidateModelConfigs:
    return getattr(config, "model_configs", CandidateModelConfigs())


def make_random_forest_regressor(
    config: Any,
    model_config: RandomForestModelConfig,
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=model_config.n_estimators,
        min_samples_leaf=model_config.min_samples_leaf,
        max_features=model_config.max_features,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
    )


def make_xgboost_regressor(config: Any, model_config: XGBoostModelConfig) -> Any:
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=model_config.n_estimators,
        max_depth=model_config.max_depth,
        learning_rate=model_config.learning_rate,
        subsample=model_config.subsample,
        colsample_bytree=model_config.colsample_bytree,
        objective=model_config.objective,
        tree_method=model_config.tree_method,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
    )


def make_random_forest_classifier(
    config: Any,
    classifier_config: ClassifierModelConfig,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=classifier_config.n_estimators,
        min_samples_leaf=classifier_config.min_samples_leaf,
        class_weight=classifier_config.class_weight,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
    )


def make_high_price_classifier(config: Any) -> Pipeline:
    classifier_config = model_configs(config).high_price_guardrail.classifier
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            (
                "classifier",
                make_random_forest_classifier(config, classifier_config),
            ),
        ]
    )


def make_token_bid_classifier(config: Any) -> Pipeline:
    classifier_config = model_configs(config).token_bid.classifier
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            (
                "classifier",
                make_random_forest_classifier(config, classifier_config),
            ),
        ]
    )


def train_high_price_classifier(
    config: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[Any | None, dict[str, Any]]:
    guardrail_config = model_configs(config).high_price_guardrail
    if not guardrail_config.enabled:
        return None, {"enabled": False}

    y_train_high = np.asarray(y_train, dtype="float64") >= float(
        guardrail_config.threshold
    )
    y_test_high = np.asarray(y_test, dtype="float64") >= float(
        guardrail_config.threshold
    )
    train_positive_count = int(y_train_high.sum())
    test_positive_count = int(y_test_high.sum())
    if train_positive_count < 25 or train_positive_count == len(y_train_high):
        return None, {
            "enabled": True,
            "trained": False,
            "reason": "not_enough_positive_or_negative_rows",
            "threshold": guardrail_config.threshold,
            "train_positive_rows": train_positive_count,
            "test_positive_rows": test_positive_count,
        }

    classifier = make_high_price_classifier(config)
    classifier.fit(X_train, y_train_high.astype("float64"))
    probabilities = high_price_probabilities(classifier, X_test)
    predicted_high = probabilities >= float(guardrail_config.low_probability)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test_high,
        predicted_high,
        average="binary",
        zero_division=0,
    )
    return classifier, {
        "enabled": True,
        "trained": True,
        "threshold": guardrail_config.threshold,
        "decision_probability": guardrail_config.low_probability,
        "train_positive_rows": train_positive_count,
        "test_positive_rows": test_positive_count,
        "test_predicted_positive_rows": int(predicted_high.sum()),
        "accuracy": float(accuracy_score(y_test_high, predicted_high)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "positive_probability_p50": float(np.quantile(probabilities, 0.50)),
        "positive_probability_p90": float(np.quantile(probabilities, 0.90)),
        "positive_probability_p99": float(np.quantile(probabilities, 0.99)),
    }


def high_price_probabilities(classifier: Any, X: pd.DataFrame) -> np.ndarray:
    probabilities = classifier.predict_proba(X)
    classes = list(getattr(classifier, "classes_", []))
    if True in classes:
        high_index = classes.index(True)
    elif 1 in classes:
        high_index = classes.index(1)
    else:
        return np.zeros(len(X), dtype="float64")
    return np.asarray(probabilities[:, high_index], dtype="float64")


def candidate_regressors(config: Any) -> tuple[dict[str, Any], dict[str, str]]:
    configs = model_configs(config)
    regressors: dict[str, Any] = {
        "direct_random_forest_leaf10_sqrt": make_random_forest_regressor(
            config,
            configs.direct_random_forest_leaf10_sqrt,
        ),
    }
    skipped: dict[str, str] = {}

    try:
        regressors["direct_xgboost"] = make_xgboost_regressor(
            config, configs.direct_xgboost
        )
        regressors["calibrated_direct_xgboost"] = make_xgboost_regressor(
            config,
            configs.calibrated_direct_xgboost,
        )
        regressors["segmented_direct_xgboost"] = make_xgboost_regressor(
            config,
            configs.segmented_direct_xgboost,
        )
        regressors["mobilization_percentage_xgboost"] = make_xgboost_regressor(
            config,
            configs.mobilization_percentage_xgboost,
        )
        regressors["token_value_mobilization_percentage_xgboost"] = (
            make_xgboost_regressor(
                config,
                configs.token_value_mobilization_percentage_xgboost,
            )
        )
    except ModuleNotFoundError:
        skipped["xgboost"] = "xgboost is not installed"

    return regressors, skipped


def build_routed_normal_regressor(config: Any, regressor: Any) -> "RoutedItemRegressor":
    routed_config = model_configs(config).routed
    return RoutedItemRegressor(
        normal_regressor=wrap_regressor(clone(regressor)),
        fallback_regressor=BlendedResidualRegressor(
            regressor=make_regression_pipeline(clone(regressor)),
        ),
        special_regressor=wrap_regressor(clone(regressor)),
        rare_item_max_history_count=routed_config.rare_item_max_history_count,
        min_route_rows=routed_config.min_route_rows,
    )


def base_candidate_name(candidate_name: str) -> str:
    if candidate_name.endswith(GUARDED_CANDIDATE_SUFFIX):
        return candidate_name[: -len(GUARDED_CANDIDATE_SUFFIX)]
    return candidate_name


def available_candidate_names(
    models: dict[str, Any],
    requested_names: tuple[str, ...] | None,
) -> list[str]:
    if not requested_names:
        return list(models)
    return [name for name in requested_names if base_candidate_name(name) in models]


def build_direct_random_forest_leaf10_sqrt(
    config: Any, regressors: dict[str, Any]
) -> Any:
    del config
    return wrap_regressor(clone(regressors["direct_random_forest_leaf10_sqrt"]))


def build_direct_xgboost(config: Any, regressors: dict[str, Any]) -> Any:
    del config
    return wrap_regressor(clone(regressors["direct_xgboost"]))


def build_calibrated_direct_xgboost(config: Any, regressors: dict[str, Any]) -> Any:
    del config
    direct_model = wrap_regressor(clone(regressors["calibrated_direct_xgboost"]))
    return PostHocLogCalibratedRegressor(regressor=clone(direct_model))


def build_segmented_direct_xgboost(config: Any, regressors: dict[str, Any]) -> Any:
    segmented_config = model_configs(config).segmented
    regressor = regressors["segmented_direct_xgboost"]
    return SegmentedRegressor(
        default_regressor=wrap_regressor(clone(regressor)),
        segment_regressor=wrap_regressor(clone(regressor)),
        min_segment_rows=segmented_config.min_segment_rows,
    )


def build_mobilization_percentage_model(config: Any, regressor: Any) -> Any:
    mobilization_config = model_configs(config).mobilization
    return MobilizationPercentageRegressor(
        base_regressor=build_routed_normal_regressor(config, regressor),
        percentage_regressor=make_regression_pipeline(clone(regressor)),
        min_mobilization_rows=mobilization_config.min_mobilization_rows,
        min_percent=mobilization_config.min_percent,
        max_percent=mobilization_config.max_percent,
        fallback_percent=mobilization_config.fallback_percent,
    )


def build_mobilization_percentage_xgboost(
    config: Any, regressors: dict[str, Any]
) -> Any:
    return build_mobilization_percentage_model(
        config,
        regressors["mobilization_percentage_xgboost"],
    )


def build_token_value_mobilization_percentage_xgboost(
    config: Any,
    regressors: dict[str, Any],
) -> Any:
    token_config = model_configs(config).token_bid
    mobilization_model = build_mobilization_percentage_model(
        config,
        regressors["token_value_mobilization_percentage_xgboost"],
    )
    return TokenBidRoutedRegressor(
        base_regressor=clone(mobilization_model),
        classifier=make_token_bid_classifier(config),
        token_value_classifier=make_token_bid_classifier(config),
        token_threshold=token_config.threshold,
        decision_probability=token_config.decision_probability,
        min_token_rows=token_config.min_token_rows,
    )


def candidate_builder_specs() -> tuple[tuple[str, str, Any], ...]:
    return (
        (
            "token_value_mobilization_percentage_xgboost",
            "token_value_mobilization_percentage_xgboost",
            build_token_value_mobilization_percentage_xgboost,
        ),
        (
            "mobilization_percentage_xgboost",
            "mobilization_percentage_xgboost",
            build_mobilization_percentage_xgboost,
        ),
        (
            "calibrated_direct_xgboost",
            "calibrated_direct_xgboost",
            build_calibrated_direct_xgboost,
        ),
        (
            "segmented_direct_xgboost",
            "segmented_direct_xgboost",
            build_segmented_direct_xgboost,
        ),
        (
            "direct_xgboost",
            "direct_xgboost",
            build_direct_xgboost,
        ),
        (
            "direct_random_forest_leaf10_sqrt",
            "direct_random_forest_leaf10_sqrt",
            build_direct_random_forest_leaf10_sqrt,
        ),
    )


def candidate_models(config: Any) -> tuple[dict[str, Any], dict[str, str]]:
    regressors, skipped = candidate_regressors(config)
    models: dict[str, Any] = {}

    for model_name, required_regressor, build_model in candidate_builder_specs():
        if required_regressor in regressors:
            models[model_name] = build_model(config, regressors)

    if config.candidate_model_names:
        requested_names = list(dict.fromkeys(config.candidate_model_names))
        requested_base_names = [base_candidate_name(name) for name in requested_names]
        missing_names = [
            name
            for name, base_name in zip(requested_names, requested_base_names)
            if base_name not in models
        ]
        if missing_names:
            skipped["requested_candidate_models"] = (
                "Unknown candidate model(s): " + ", ".join(missing_names)
            )
        models = {
            base_name: models[base_name]
            for base_name in dict.fromkeys(requested_base_names)
            if base_name in models
        }

    return models, skipped
