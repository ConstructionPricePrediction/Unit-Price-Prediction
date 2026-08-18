from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from prediction.market_indexes import (
    MARKET_INDEX_FEATURES,
    add_market_index_features,
)


DEFAULT_PRICE_KINDS = ("awarded_bid", "low_bid")
DEFAULT_MIN_UNIT_PRICE = 0.01
DEFAULT_MAX_UNIT_PRICE = 1_000_000.0

RAW_COLUMNS = [
    "source_agency",
    "source_state",
    "source_period_month",
    "project_number",
    "contract_id",
    "job_number",
    "county",
    "district",
    "region",
    "letting_date",
    "bid_year",
    "bid_quarter",
    "agency_item_code",
    "item_description_clean",
    "project_description",
    "quantity",
    "estimated_total_project_cost",
    "material_cost_index",
    "unit_normalized",
    "price_kind",
    "unit_price",
    "usable_for_training",
]

STRING_COLUMNS = [
    "source_agency",
    "source_state",
    "source_period_month",
    "project_number",
    "contract_id",
    "job_number",
    "county",
    "district",
    "region",
    "letting_date",
    "bid_quarter",
    "agency_item_code",
    "item_description_clean",
    "project_description",
    "unit_normalized",
    "price_kind",
    "usable_for_training",
]

NUMERIC_FEATURES = [
    "quantity",
    "log_quantity",
    "effective_year",
    "effective_month",
    "effective_quarter",
    "days_since_2010",
    "description_word_count",
    "description_char_count",
    "project_description_word_count",
    "project_description_char_count",
    "spec_number_count",
    "has_measurement_spec",
    "is_lump_sum",
    "is_each_unit",
    "is_quantity_one",
    "is_low_quantity",
    "is_high_quantity",
    "item_has_mobilization",
    "item_has_removal",
    "item_has_maintenance",
    "item_has_structure",
    "item_has_system",
    "item_has_electrical",
    "item_has_water",
    "item_has_painting",
    "item_has_project_scale_keyword",
    "is_lump_sum_or_mobilization",
    "project_scope_item_count",
    "project_scope_distinct_item_count",
    "project_scope_distinct_unit_count",
    "project_scope_total_quantity",
    "project_scope_total_log_quantity",
    "project_scope_lump_sum_item_count",
    "project_scope_mobilization_item_count",
    "project_scope_each_item_count",
    "project_scope_high_quantity_item_count",
    "project_scope_same_family_item_count",
    "project_scope_same_unit_item_count",
] + MARKET_INDEX_FEATURES

CATEGORICAL_FEATURES = [
    "source_agency",
    "source_state",
    "district",
    "region",
    "county",
    "unit_normalized",
    "agency_item_code",
    "item_code_prefix",
    "item_description_clean",
    "project_description_clean",
    "item_family",
    "project_family",
    "quantity_bucket",
]

AUXILIARY_NUMERIC_FEATURES = [
    "project_total_cost",
    "log_project_total_cost",
]

MODEL_FEATURES = NUMERIC_FEATURES + AUXILIARY_NUMERIC_FEATURES + CATEGORICAL_FEATURES

HISTORICAL_GROUP_STATS = (
    "count",
    "mean",
    "median",
    "std",
    "q10",
    "q25",
    "q75",
    "q90",
    "max",
    "iqr",
    "spread",
    "cv",
    "seen",
)
HISTORICAL_RECENT_STATS = ("count", "mean", "median", "q90", "max", "seen")
HISTORICAL_DERIVED_FEATURES = (
    "hist_item_unit_recent_to_all_median",
    "hist_item_unit_recent_to_all_mean",
    "hist_item_unit_recent_to_all_max",
    "hist_item_unit_age_days",
)
HISTORICAL_BASELINE_FEATURE = "hist_item_unit_median"
HISTORICAL_BASELINE_COUNT_FEATURE = "hist_item_unit_count"
LUMP_SUM_SEGMENT_FEATURE = "is_lump_sum_or_mobilization"
ITEM_ROUTE_LABELS = ("normal", "ls", "mobilization", "rare_item")
SPECIAL_ITEM_ROUTES = ("ls", "mobilization", "rare_item")
ITEM_CONTEXT_TEXT_FEATURES = (
    "source_agency",
    "source_state",
    "unit_normalized",
    "item_code_prefix",
    "item_description_clean",
    "item_family",
    "project_family",
)
ITEM_CONTEXT_EMBEDDING_COMPONENTS = 64
ITEM_CONTEXT_TFIDF_MAX_FEATURES = 8_000
SIMILAR_ITEM_PRICE_STATS = ("count", "median", "q25", "q75", "iqr", "max_similarity")
SIMILAR_ITEM_PRICE_FEATURES = [
    f"hist_similar_item_price_{stat}" for stat in SIMILAR_ITEM_PRICE_STATS
]


@dataclass(frozen=True)
class HistoricalFeatureSpec:
    name: str
    columns: tuple[str, ...]


HISTORICAL_FEATURE_SPECS = (
    HistoricalFeatureSpec(
        "hist_item_unit", ("source_agency", "agency_item_code", "unit_normalized")
    ),
    HistoricalFeatureSpec(
        "hist_quantity_item_unit",
        ("source_agency", "agency_item_code", "unit_normalized", "quantity_bucket"),
    ),
    HistoricalFeatureSpec(
        "hist_district_item_unit",
        ("source_agency", "district", "agency_item_code", "unit_normalized"),
    ),
    HistoricalFeatureSpec(
        "hist_state_family_unit",
        ("source_state", "item_family", "unit_normalized"),
    ),
    HistoricalFeatureSpec(
        "hist_district_family_unit",
        ("source_state", "district", "item_family", "unit_normalized"),
    ),
)
RECENT_HISTORICAL_FEATURE_SPEC = HistoricalFeatureSpec(
    "hist_recent_item_unit",
    ("source_agency", "agency_item_code", "unit_normalized"),
)
HISTORICAL_NUMERIC_FEATURES = (
    [
        f"{spec.name}_{stat}"
        for spec in HISTORICAL_FEATURE_SPECS
        for stat in HISTORICAL_GROUP_STATS
    ]
    + [
        f"{RECENT_HISTORICAL_FEATURE_SPEC.name}_{stat}"
        for stat in HISTORICAL_RECENT_STATS
    ]
    + list(HISTORICAL_DERIVED_FEATURES)
    + SIMILAR_ITEM_PRICE_FEATURES
)


def all_model_features() -> list[str]:
    return MODEL_FEATURES + HISTORICAL_NUMERIC_FEATURES


QUANTITY_BUCKETS = [0, 10, 100, 1_000, 10_000, 100_000, np.inf]
QUANTITY_BUCKET_LABELS = ["0-10", "10-100", "100-1k", "1k-10k", "10k-100k", "100k+"]

UPPERCASE_CATEGORICAL_FEATURES = {
    "source_agency",
    "source_state",
    "district",
    "region",
    "county",
    "unit_normalized",
    "agency_item_code",
    "item_code_prefix",
    "item_description_clean",
    "project_description_clean",
}

ITEM_FAMILY_PATTERNS = [
    ("asphalt", r"\b(?:ASPH|HMA|HOT MIX|SUPERPAVE|BITUM|ACP|ASPHALT|PAVEMENT)\b"),
    ("drainage", r"\b(?:PIPE|CULVERT|DRAIN|INLET|MANHOLE|SEWER|STORM)\b"),
    ("sidewalk", r"\b(?:SIDEWALK|CURB|GUTTER|RAMP|ADA)\b"),
    ("concrete", r"\b(?:CONC|CONCRETE|CEMENT|PCC)\b"),
    ("earthwork", r"\b(?:EXCAV|EMBANK|EARTH|SUBGRADE|BORROW|GRADING)\b"),
    ("guardrail", r"\b(?:GUARD|RAIL|MBGF|W-BEAM|BARRIER)\b"),
    ("traffic", r"\b(?:SIGN|STRIP|MARKING|SIGNAL|TRAFFIC|DELINEATOR)\b"),
    ("bridge", r"\b(?:BRIDGE|BEAM|DECK|RAIL|STRUCTURE|ABUTMENT)\b"),
]

PROJECT_FAMILY_PATTERNS = [
    ("bridge", r"\b(?:BRIDGE|STRUCTURE|DECK|ABUTMENT|CULVERT)\b"),
    ("resurfacing", r"\b(?:RESURF|OVERLAY|MILL|PAVEMENT|ASPHALT|HMA)\b"),
    ("maintenance", r"\b(?:MAINT|REPAIR|PRESERV|REHAB)\b"),
    ("safety", r"\b(?:SAFETY|SIGNAL|SIGN|STRIP|LIGHT|GUARD)\b"),
    ("drainage", r"\b(?:DRAIN|SEWER|STORM|PIPE|INLET)\b"),
]

MEASUREMENT_SPEC_PATTERN = (
    r"(?:\b\d+(?:\.\d+)?\s*(?:IN|INCH|FT|FOOT|FEET|YD|CY|SY|TON|LB|GAL|ACRE|PSI)\b|"
    r"\d+(?:\.\d+)?\s*[\"'])"
)


def composite_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    key = frame[columns[0]].astype("string").fillna("UNKNOWN")
    for column in columns[1:]:
        key = key.str.cat(
            frame[column].astype("string").fillna("UNKNOWN"), sep="\u001f"
        )
    return key


def item_context_text(
    frame: pd.DataFrame,
    columns: tuple[str, ...] = ITEM_CONTEXT_TEXT_FEATURES,
) -> pd.Series:
    pieces = []
    for column in columns:
        if column in frame.columns:
            pieces.append(frame[column].astype("string").fillna("UNKNOWN"))
        else:
            pieces.append(pd.Series("UNKNOWN", index=frame.index, dtype="string"))
    return pd.concat(pieces, axis=1).agg(" ".join, axis=1).str.upper()


def safe_ratio(
    numerator: pd.Series | np.ndarray,
    denominator: pd.Series | np.ndarray,
    fallback: float,
) -> np.ndarray:
    numerator_array = np.asarray(numerator, dtype="float64")
    denominator_array = np.asarray(denominator, dtype="float64")
    ratio = np.divide(
        numerator_array,
        denominator_array,
        out=np.repeat(float(fallback), len(numerator_array)).astype("float64"),
        where=np.isfinite(denominator_array) & (np.abs(denominator_array) > 1e-9),
    )
    ratio[~np.isfinite(ratio)] = float(fallback)
    return ratio


def safe_scalar_ratio(numerator: float, denominator: float, fallback: float) -> float:
    if (
        not np.isfinite(numerator)
        or not np.isfinite(denominator)
        or abs(denominator) <= 1e-9
    ):
        return float(fallback)
    return float(numerator / denominator)


class DescriptionEmbeddingTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        n_components: int = ITEM_CONTEXT_EMBEDDING_COMPONENTS,
        max_features: int = ITEM_CONTEXT_TFIDF_MAX_FEATURES,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        stop_words: str | None = "english",
        analyzer: str = "word",
        feature_prefix: str = "item_context_embedding",
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.stop_words = stop_words
        self.analyzer = analyzer
        self.feature_prefix = feature_prefix
        self.random_state = random_state

    def fit(self, X, y=None) -> "DescriptionEmbeddingTransformer":
        texts = self._texts(X)
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            stop_words=self.stop_words,
            analyzer=self.analyzer,
        )
        try:
            matrix = self.vectorizer_.fit_transform(texts)
        except ValueError:
            self.active_components_ = 0
            self.svd_ = None
            return self

        if matrix.shape[1] <= 1:
            self.active_components_ = matrix.shape[1]
            self.svd_ = None
            return self

        self.active_components_ = min(self.n_components, matrix.shape[1] - 1)
        self.svd_ = TruncatedSVD(
            n_components=self.active_components_,
            random_state=self.random_state,
        ).fit(matrix)
        return self

    def transform(self, X) -> np.ndarray:
        texts = self._texts(X)
        result = np.zeros((len(texts), self.n_components), dtype="float64")
        if getattr(self, "active_components_", 0) == 0:
            return result

        matrix = self.vectorizer_.transform(texts)
        if self.svd_ is None:
            embedded = matrix.toarray()
        else:
            embedded = self.svd_.transform(matrix)

        width = min(self.n_components, embedded.shape[1])
        result[:, :width] = embedded[:, :width]
        return result

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(
            [
                f"{self.feature_prefix}_{index + 1:02d}"
                for index in range(self.n_components)
            ],
            dtype=object,
        )

    @staticmethod
    def _texts(values) -> np.ndarray:
        array = np.asarray(values, dtype=object)
        if array.ndim == 2:
            frame = pd.DataFrame(array)
            return frame.fillna("UNKNOWN").astype(str).agg(" ".join, axis=1).to_numpy()
        return pd.Series(array).fillna("UNKNOWN").astype(str).to_numpy()


class SimilarItemPriceStore:
    def __init__(
        self,
        text_columns: tuple[str, ...] = ITEM_CONTEXT_TEXT_FEATURES,
        n_neighbors: int = 25,
        min_similarity: float = 0.18,
        max_features: int = 20_000,
    ) -> None:
        self.text_columns = text_columns
        self.n_neighbors = n_neighbors
        self.min_similarity = min_similarity
        self.max_features = max_features

    def fit(
        self, frame: pd.DataFrame, fallback_frame: pd.DataFrame
    ) -> "SimilarItemPriceStore":
        self.fallbacks_ = self._fallback_values(fallback_frame)
        self.active_ = False
        if frame.empty:
            return self

        contexts = item_context_text(frame, self.text_columns)
        grouped = frame.assign(_item_context=contexts).groupby(
            "_item_context", observed=False
        )["unit_price"]
        stats = grouped.agg(count="count", median="median")
        quantiles = grouped.quantile([0.25, 0.75]).unstack()
        stats["q25"] = quantiles[0.25]
        stats["q75"] = quantiles[0.75]
        stats["iqr"] = stats["q75"] - stats["q25"]
        stats = stats[stats["count"].gt(0)]
        if len(stats) < 2:
            return self

        self.stats_ = stats.astype("float64").reset_index()
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=self.max_features,
            min_df=1,
        )
        try:
            matrix = self.vectorizer_.fit_transform(self.stats_["_item_context"])
        except ValueError:
            return self

        if matrix.shape[0] < 2 or matrix.shape[1] == 0:
            return self

        neighbors = min(max(int(self.n_neighbors), 1), matrix.shape[0])
        self.neighbor_model_ = NearestNeighbors(
            n_neighbors=neighbors,
            metric="cosine",
            algorithm="brute",
        ).fit(matrix)
        self.active_ = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = self._fallback_frame(len(frame))
        if not getattr(self, "active_", False) or frame.empty:
            return result

        query_matrix = self.vectorizer_.transform(
            item_context_text(frame, self.text_columns)
        )
        distances, indices = self.neighbor_model_.kneighbors(query_matrix)
        similarities = np.maximum(1.0 - distances, 0.0)

        stats = self.stats_
        for row_index in range(len(frame)):
            row_similarities = similarities[row_index]
            mask = row_similarities >= self.min_similarity
            if not mask.any():
                continue

            neighbor_stats = stats.iloc[indices[row_index][mask]]
            weights = row_similarities[mask]
            if not np.isfinite(weights).any() or weights.sum() <= 0:
                continue

            result.iat[
                row_index, result.columns.get_loc("hist_similar_item_price_count")
            ] = float(neighbor_stats["count"].sum())
            for stat in ("median", "q25", "q75", "iqr"):
                result.iat[
                    row_index, result.columns.get_loc(f"hist_similar_item_price_{stat}")
                ] = float(np.average(neighbor_stats[stat], weights=weights))
            result.iat[
                row_index,
                result.columns.get_loc("hist_similar_item_price_max_similarity"),
            ] = float(weights.max())
        return result

    def _fallback_frame(self, rows: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                column: np.repeat(value, rows).astype("float64")
                for column, value in self.fallbacks_.items()
            }
        )

    @staticmethod
    def _fallback_values(frame: pd.DataFrame) -> dict[str, float]:
        values = frame["unit_price"].astype("float64")
        if len(values):
            median = float(values.median())
            q25 = float(values.quantile(0.25))
            q75 = float(values.quantile(0.75))
        else:
            median = q25 = q75 = 0.0
        return {
            "hist_similar_item_price_count": 0.0,
            "hist_similar_item_price_median": median,
            "hist_similar_item_price_q25": q25,
            "hist_similar_item_price_q75": q75,
            "hist_similar_item_price_iqr": max(q75 - q25, 0.0),
            "hist_similar_item_price_max_similarity": 0.0,
        }


class HistoricalFeatureStore:
    def __init__(
        self,
        specs: tuple[HistoricalFeatureSpec, ...] = HISTORICAL_FEATURE_SPECS,
        recent_spec: HistoricalFeatureSpec = RECENT_HISTORICAL_FEATURE_SPEC,
        recent_days: int = 365,
        similar_item_neighbors: int = 25,
        similar_item_min_similarity: float = 0.18,
    ) -> None:
        self.specs = specs
        self.recent_spec = recent_spec
        self.recent_days = recent_days
        self.similar_item_neighbors = similar_item_neighbors
        self.similar_item_min_similarity = similar_item_min_similarity

    def fit(self, frame: pd.DataFrame) -> "HistoricalFeatureStore":
        self._build_state(frame, fallback_frame=frame)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[MODEL_FEATURES].copy()
        for spec in self.specs:
            keys = composite_key(frame, list(spec.columns))
            for stat in HISTORICAL_GROUP_STATS:
                column = f"{spec.name}_{stat}"
                result[column] = keys.map(self.mappings_.get(column, {})).astype(
                    "float64"
                )
                result[column] = result[column].fillna(
                    self._fallback_for_column(column)
                )

        recent_keys = composite_key(frame, list(self.recent_spec.columns))
        for stat in HISTORICAL_RECENT_STATS:
            column = f"{self.recent_spec.name}_{stat}"
            result[column] = recent_keys.map(self.mappings_.get(column, {})).astype(
                "float64"
            )
            result[column] = result[column].fillna(self._fallback_for_column(column))

        result["hist_item_unit_recent_to_all_median"] = safe_ratio(
            result["hist_recent_item_unit_median"],
            result["hist_item_unit_median"],
            fallback=1.0,
        )
        result["hist_item_unit_recent_to_all_mean"] = safe_ratio(
            result["hist_recent_item_unit_mean"],
            result["hist_item_unit_mean"],
            fallback=1.0,
        )
        result["hist_item_unit_recent_to_all_max"] = safe_ratio(
            result["hist_recent_item_unit_max"],
            result["hist_item_unit_max"],
            fallback=1.0,
        )
        result["hist_item_unit_age_days"] = recent_keys.map(
            self.mappings_.get("hist_item_unit_last_seen_days_since_2010", {})
        ).astype("float64")
        result["hist_item_unit_age_days"] = (
            result["days_since_2010"] - result["hist_item_unit_age_days"]
        ).clip(lower=0)
        result["hist_item_unit_age_days"] = result["hist_item_unit_age_days"].fillna(
            self._fallback_for_column("hist_item_unit_age_days")
        )

        if hasattr(self, "similar_item_store_"):
            similar_features = self.similar_item_store_.transform(frame)
        else:
            similar_features = self._legacy_similar_item_fallback(len(frame))
        for column in SIMILAR_ITEM_PRICE_FEATURES:
            result[column] = similar_features[column].to_numpy()

        return result

    def transform_time_folds(self, frame: pd.DataFrame, n_folds: int) -> pd.DataFrame:
        if n_folds < 2 or len(frame) < n_folds:
            return self.transform(frame)

        result = frame[MODEL_FEATURES].copy()
        for column in HISTORICAL_NUMERIC_FEATURES:
            result[column] = self._fallback_for_column(column)

        fold_edges = np.linspace(0, len(frame), n_folds + 1, dtype=int)
        for fold_number in range(n_folds):
            start, end = fold_edges[fold_number], fold_edges[fold_number + 1]
            if start == end:
                continue

            prior = frame.iloc[:start]
            current = frame.iloc[start:end]
            fold_store = HistoricalFeatureStore(
                specs=self.specs,
                recent_spec=self.recent_spec,
                recent_days=self.recent_days,
                similar_item_neighbors=self.similar_item_neighbors,
                similar_item_min_similarity=self.similar_item_min_similarity,
            )
            fold_store._build_state(prior, fallback_frame=frame)
            fold_features = fold_store.transform(current)
            result.loc[current.index, HISTORICAL_NUMERIC_FEATURES] = fold_features[
                HISTORICAL_NUMERIC_FEATURES
            ].to_numpy()

        return result

    def _build_state(self, frame: pd.DataFrame, fallback_frame: pd.DataFrame) -> None:
        self.fallbacks_ = self._fallback_values(fallback_frame)
        self.mappings_: dict[str, dict[str, float]] = {}
        for spec in self.specs:
            self.mappings_.update(self._group_stat_mappings(frame, spec))

        recent = frame
        if len(frame) and frame["effective_date"].notna().any():
            recent_start = frame["effective_date"].max() - pd.Timedelta(
                days=self.recent_days
            )
            recent = frame[frame["effective_date"].ge(recent_start)]
        self.mappings_.update(self._recent_stat_mappings(recent, self.recent_spec))
        self.similar_item_store_ = SimilarItemPriceStore(
            n_neighbors=self.similar_item_neighbors,
            min_similarity=self.similar_item_min_similarity,
        ).fit(frame, fallback_frame)

    def _fallback_for_column(self, column: str) -> float:
        if hasattr(self, "fallbacks_") and column in self.fallbacks_:
            return float(self.fallbacks_[column])
        if (
            column.endswith("_count")
            or column.endswith("_seen")
            or column.endswith("_std")
        ):
            return 0.0
        if column.endswith("_spread") or column.endswith("_cv"):
            return 0.0
        if column.endswith("_recent_to_all_median"):
            return 1.0
        if column.endswith("_recent_to_all_mean"):
            return 1.0
        if column.endswith("_recent_to_all_max"):
            return 1.0
        if column.endswith("_age_days"):
            return 9999.0
        if "median" in column:
            return float(
                getattr(self, "fallbacks_", {}).get("hist_item_unit_median", 0.0)
            )
        if "mean" in column:
            return float(
                getattr(self, "fallbacks_", {}).get("hist_item_unit_mean", 0.0)
            )
        if "q10" in column or "q25" in column:
            return float(getattr(self, "fallbacks_", {}).get("hist_item_unit_q25", 0.0))
        if "q75" in column or "q90" in column or "max" in column:
            return float(getattr(self, "fallbacks_", {}).get("hist_item_unit_q75", 0.0))
        return 0.0

    def _fallback_values(self, frame: pd.DataFrame) -> dict[str, float]:
        values = frame["unit_price"].astype("float64")
        if len(values):
            mean = float(values.mean())
            median = float(values.median())
            q25 = float(values.quantile(0.25))
            q75 = float(values.quantile(0.75))
            q90 = float(values.quantile(0.90))
            max_value = float(values.max())
        else:
            mean = median = q25 = q75 = q90 = max_value = 0.0
        iqr = max(q75 - q25, 0.0)

        fallbacks: dict[str, float] = {}
        for spec in self.specs:
            fallbacks[f"{spec.name}_count"] = 0.0
            fallbacks[f"{spec.name}_mean"] = mean
            fallbacks[f"{spec.name}_median"] = median
            fallbacks[f"{spec.name}_std"] = 0.0
            fallbacks[f"{spec.name}_q10"] = q25
            fallbacks[f"{spec.name}_q25"] = q25
            fallbacks[f"{spec.name}_q75"] = q75
            fallbacks[f"{spec.name}_q90"] = q90
            fallbacks[f"{spec.name}_max"] = max_value
            fallbacks[f"{spec.name}_iqr"] = iqr
            fallbacks[f"{spec.name}_spread"] = safe_scalar_ratio(q90, q25, fallback=1.0)
            fallbacks[f"{spec.name}_cv"] = 0.0
            fallbacks[f"{spec.name}_seen"] = 0.0

        fallbacks[f"{self.recent_spec.name}_count"] = 0.0
        fallbacks[f"{self.recent_spec.name}_mean"] = mean
        fallbacks[f"{self.recent_spec.name}_median"] = median
        fallbacks[f"{self.recent_spec.name}_q90"] = q90
        fallbacks[f"{self.recent_spec.name}_max"] = max_value
        fallbacks[f"{self.recent_spec.name}_seen"] = 0.0
        fallbacks["hist_item_unit_recent_to_all_median"] = 1.0
        fallbacks["hist_item_unit_recent_to_all_mean"] = 1.0
        fallbacks["hist_item_unit_recent_to_all_max"] = 1.0
        fallbacks["hist_item_unit_age_days"] = 9999.0
        fallbacks.update(
            {
                "hist_similar_item_price_count": 0.0,
                "hist_similar_item_price_median": median,
                "hist_similar_item_price_q25": q25,
                "hist_similar_item_price_q75": q75,
                "hist_similar_item_price_iqr": iqr,
                "hist_similar_item_price_max_similarity": 0.0,
            }
        )
        return fallbacks

    def _legacy_similar_item_fallback(self, rows: int) -> pd.DataFrame:
        median = float(self.fallbacks_.get("hist_item_unit_median", 0.0))
        q25 = float(self.fallbacks_.get("hist_item_unit_q25", median))
        q75 = float(self.fallbacks_.get("hist_item_unit_q75", median))
        return pd.DataFrame(
            {
                "hist_similar_item_price_count": np.repeat(0.0, rows),
                "hist_similar_item_price_median": np.repeat(median, rows),
                "hist_similar_item_price_q25": np.repeat(q25, rows),
                "hist_similar_item_price_q75": np.repeat(q75, rows),
                "hist_similar_item_price_iqr": np.repeat(max(q75 - q25, 0.0), rows),
                "hist_similar_item_price_max_similarity": np.repeat(0.0, rows),
            }
        )

    def _group_stat_mappings(
        self,
        frame: pd.DataFrame,
        spec: HistoricalFeatureSpec,
    ) -> dict[str, dict[str, float]]:
        columns = {f"{spec.name}_{stat}": {} for stat in HISTORICAL_GROUP_STATS}
        if frame.empty:
            return columns

        keyed = frame.assign(_key=composite_key(frame, list(spec.columns)))
        grouped = keyed.groupby("_key", observed=False)["unit_price"]
        stats = grouped.agg(
            count="count", mean="mean", median="median", std="std", max="max"
        )
        quantiles = grouped.quantile([0.10, 0.25, 0.75, 0.90]).unstack()
        stats["q10"] = quantiles[0.10]
        stats["q25"] = quantiles[0.25]
        stats["q75"] = quantiles[0.75]
        stats["q90"] = quantiles[0.90]
        stats["std"] = stats["std"].fillna(0.0)
        stats["iqr"] = stats["q75"] - stats["q25"]
        stats["spread"] = safe_ratio(stats["q90"], stats["q10"], fallback=1.0)
        stats["cv"] = safe_ratio(stats["std"], stats["median"], fallback=0.0)
        stats["seen"] = 1.0

        return {
            f"{spec.name}_{stat}": stats[stat].astype("float64").to_dict()
            for stat in HISTORICAL_GROUP_STATS
        }

    def _recent_stat_mappings(
        self,
        frame: pd.DataFrame,
        spec: HistoricalFeatureSpec,
    ) -> dict[str, dict[str, float]]:
        columns = {f"{spec.name}_{stat}": {} for stat in HISTORICAL_RECENT_STATS}
        if frame.empty:
            return columns

        keyed = frame.assign(_key=composite_key(frame, list(spec.columns)))
        grouped = keyed.groupby("_key", observed=False)["unit_price"]
        stats = grouped.agg(
            count="count",
            mean="mean",
            median="median",
            max="max",
        )
        stats["q90"] = grouped.quantile(0.90)
        stats["seen"] = 1.0
        mappings = {
            f"{spec.name}_{stat}": stats[stat].astype("float64").to_dict()
            for stat in HISTORICAL_RECENT_STATS
        }
        if "effective_date" in keyed.columns:
            last_seen_days = keyed.groupby("_key", observed=False)[
                "days_since_2010"
            ].max()
            mappings["hist_item_unit_last_seen_days_since_2010"] = (
                last_seen_days.astype("float64").to_dict()
            )
        return mappings


def build_feature_matrices(
    config: Any,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[HistoricalFeatureStore, pd.DataFrame, pd.DataFrame]:
    historical_store = HistoricalFeatureStore(
        recent_days=config.recent_history_days,
        similar_item_neighbors=config.similar_item_neighbors,
        similar_item_min_similarity=config.similar_item_min_similarity,
    ).fit(train)
    X_train = historical_store.transform_time_folds(train, config.historical_time_folds)
    X_test = historical_store.transform(test)
    return historical_store, X_train, X_test


def load_training_frame(config: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_status: dict[str, Any] = {
        "source": "processed_csvs",
        "usable_rows_cache_enabled": config.use_usable_rows_cache,
        "usable_rows_path": str(config.usable_rows_path)
        if config.usable_rows_path
        else None,
        "used_usable_rows_cache": False,
    }

    if config.use_usable_rows_cache and config.usable_rows_path is not None:
        usable_rows_path = Path(config.usable_rows_path)
        config_miss_reason = usable_rows_cache_config_miss_reason(config)
        if config_miss_reason:
            cache_status["usable_rows_cache_miss_reason"] = config_miss_reason
        elif usable_rows_path.exists():
            try:
                cached = load_usable_rows_csv(usable_rows_path)
                missing_columns = missing_required_cached_columns(cached)
                if missing_columns:
                    cache_status["usable_rows_cache_miss_reason"] = (
                        "missing_columns: " + ", ".join(missing_columns)
                    )
                else:
                    prepared = filter_cached_usable_rows(cached, config)
                    usable_rows_before_limit = len(prepared)
                    prepared = limit_training_rows(prepared, config.max_training_rows)
                    cache_status.update(
                        {
                            "source": "usable_rows_csv",
                            "used_usable_rows_cache": True,
                            "loaded_rows": len(cached),
                            "usable_rows_before_limit": usable_rows_before_limit,
                            "usable_rows_after_limit": len(prepared),
                            "max_rows_per_file_ignored": config.max_rows_per_file
                            is not None,
                        }
                    )
                    return prepared, cache_status
            except Exception as exc:
                cache_status["usable_rows_cache_miss_reason"] = (
                    f"{type(exc).__name__}: {exc}"
                )
        else:
            cache_status["usable_rows_cache_miss_reason"] = "file_not_found"

    raw = load_processed_data(
        data_root=config.data_root,
        agencies=list(config.agencies) if config.agencies else None,
        max_rows_per_file=config.max_rows_per_file,
    )
    prepared = prepare_training_frame(
        raw,
        price_kinds=config.price_kinds,
        min_unit_price=config.min_unit_price,
        max_unit_price=config.max_unit_price,
    )
    usable_rows_before_limit = len(prepared)
    prepared = limit_training_rows(prepared, config.max_training_rows)
    cache_status.update(
        {
            "loaded_rows": len(raw),
            "usable_rows_before_limit": usable_rows_before_limit,
            "usable_rows_after_limit": len(prepared),
        }
    )
    return prepared, cache_status


def usable_rows_cache_config_miss_reason(config: Any) -> str | None:
    cached_price_kinds = {price_kind.lower() for price_kind in DEFAULT_PRICE_KINDS}
    requested_price_kinds = {price_kind.lower() for price_kind in config.price_kinds}
    if not requested_price_kinds.issubset(cached_price_kinds):
        return "requested_price_kinds_not_in_cached_export"
    if config.min_unit_price < DEFAULT_MIN_UNIT_PRICE:
        return "requested_min_unit_price_below_cached_export"
    if config.max_unit_price > DEFAULT_MAX_UNIT_PRICE:
        return "requested_max_unit_price_above_cached_export"
    return None


def load_usable_rows_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["effective_date"], low_memory=False)
    frame = add_market_index_features(frame)
    for column in ("quantity", "unit_price"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if any(column not in frame.columns for column in AUXILIARY_NUMERIC_FEATURES):
        frame = add_project_scope_features(frame)
    for column in (
        NUMERIC_FEATURES + AUXILIARY_NUMERIC_FEATURES + ["quantity", "unit_price"]
    ):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_FEATURES + ["price_kind", "usable_for_training"]:
        if column in frame.columns:
            frame[column] = frame[column].astype("string")
    return frame


def missing_required_cached_columns(frame: pd.DataFrame) -> list[str]:
    required_columns = set(MODEL_FEATURES) | {
        "effective_date",
        "unit_price",
        "price_kind",
        "source_agency",
    }
    return sorted(column for column in required_columns if column not in frame.columns)


def filter_cached_usable_rows(frame: pd.DataFrame, config: Any) -> pd.DataFrame:
    filtered = frame.copy()
    if config.agencies:
        wanted_agencies = {agency.upper() for agency in config.agencies}
        filtered = filtered[
            filtered["source_agency"].astype("string").str.upper().isin(wanted_agencies)
        ]

    normalized_price_kinds = {price_kind.lower() for price_kind in config.price_kinds}
    filtered = filtered[
        filtered["price_kind"].astype("string").str.lower().isin(normalized_price_kinds)
    ]
    filtered = filtered[
        filtered["unit_price"].between(config.min_unit_price, config.max_unit_price)
        & np.isfinite(filtered["unit_price"])
        & np.isfinite(filtered["quantity"])
        & filtered["quantity"].gt(0)
        & filtered["effective_date"].notna()
    ]
    return filtered.sort_values("effective_date").reset_index(drop=True)


def limit_training_rows(frame: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None or len(frame) <= max_rows:
        return frame

    ordered = frame.sort_values("effective_date").reset_index(drop=True)
    positions = np.linspace(0, len(ordered) - 1, int(max_rows), dtype=int)
    return ordered.iloc[np.unique(positions)].reset_index(drop=True)


def make_preprocessor() -> ColumnTransformer:
    numeric_features = NUMERIC_FEATURES + HISTORICAL_NUMERIC_FEATURES
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            (
                "encoder",
                TargetEncoder(
                    target_type="continuous",
                    smooth="auto",
                    cv=5,
                ),
            ),
        ]
    )
    item_context_pipeline = Pipeline(
        steps=[
            (
                "embedding",
                DescriptionEmbeddingTransformer(
                    n_components=ITEM_CONTEXT_EMBEDDING_COMPONENTS,
                    max_features=ITEM_CONTEXT_TFIDF_MAX_FEATURES,
                    ngram_range=(1, 2),
                    stop_words="english",
                    feature_prefix="item_context_embedding",
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            (
                "item_context_embedding",
                item_context_pipeline,
                list(ITEM_CONTEXT_TEXT_FEATURES),
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def discover_processed_csvs(
    data_root: Path, agencies: list[str] | None = None
) -> list[Path]:
    data_root = Path(data_root)
    if agencies:
        wanted = {agency.upper() for agency in agencies}
        paths = [
            path
            for agency in wanted
            for path in (data_root / agency).glob("*_cleaned.csv")
        ]
    else:
        paths = list(data_root.glob("*/*_cleaned.csv"))
    return sorted(path for path in paths if path.is_file())


def load_processed_data(
    data_root: Path,
    agencies: list[str] | None = None,
    max_rows_per_file: int | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in discover_processed_csvs(data_root, agencies):
        frame = pd.read_csv(
            path,
            usecols=lambda column: column in RAW_COLUMNS,
            dtype={column: "string" for column in STRING_COLUMNS},
            nrows=max_rows_per_file,
            low_memory=False,
        )
        for column in RAW_COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.NA
        frames.append(frame[RAW_COLUMNS])

    if not frames:
        agency_note = f" for agencies {', '.join(agencies)}" if agencies else ""
        raise FileNotFoundError(
            f"No processed CSV files found under {data_root}{agency_note}."
        )

    return pd.concat(frames, ignore_index=True)


def prepare_training_frame(
    frame: pd.DataFrame,
    price_kinds: list[str] | tuple[str, ...] = DEFAULT_PRICE_KINDS,
    min_unit_price: float = 0.01,
    max_unit_price: float = 1_000_000.0,
) -> pd.DataFrame:
    frame = add_model_features(frame)
    normalized_price_kinds = {price_kind.lower() for price_kind in price_kinds}

    usable = (
        frame["usable_for_training"]
        .astype("string")
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )
    valid_price_kind = (
        frame["price_kind"].astype("string").str.lower().isin(normalized_price_kinds)
    )
    valid_numeric = (
        frame["quantity"].gt(0)
        & frame["unit_price"].between(min_unit_price, max_unit_price)
        & np.isfinite(frame["quantity"])
        & np.isfinite(frame["unit_price"])
    )
    valid_date = frame["effective_date"].notna()
    valid_unit = frame["unit_normalized"].notna() & frame["unit_normalized"].ne(
        "UNKNOWN"
    )

    prepared = frame[
        usable & valid_price_kind & valid_numeric & valid_date & valid_unit
    ].copy()
    prepared = add_project_scope_features(prepared)
    prepared = prepared.sort_values("effective_date").reset_index(drop=True)
    return prepared


def add_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in RAW_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")
    frame["estimated_total_project_cost"] = pd.to_numeric(
        frame["estimated_total_project_cost"],
        errors="coerce",
    )
    frame["material_cost_index"] = pd.to_numeric(
        frame["material_cost_index"], errors="coerce"
    )
    frame["bid_year"] = pd.to_numeric(frame["bid_year"], errors="coerce")

    description = normalize_text(frame["item_description_clean"]).str.upper()
    project_description = normalize_text(frame["project_description"]).str.upper()
    frame["item_description_clean"] = description
    frame["project_description_clean"] = project_description
    frame["effective_date"] = derive_effective_date(frame)
    frame["effective_year"] = frame["effective_date"].dt.year.astype("float64")
    frame["effective_month"] = frame["effective_date"].dt.month.astype("float64")
    frame["effective_quarter"] = frame["effective_date"].dt.quarter.astype("float64")
    frame["days_since_2010"] = (
        frame["effective_date"] - pd.Timestamp("2010-01-01")
    ).dt.days.astype("float64")

    clipped_quantity = frame["quantity"].clip(lower=0)
    frame["log_quantity"] = np.log1p(clipped_quantity)
    frame["quantity_bucket"] = pd.cut(
        clipped_quantity,
        bins=QUANTITY_BUCKETS,
        labels=QUANTITY_BUCKET_LABELS,
        include_lowest=True,
    ).astype("string")

    description_for_counts = description.fillna("")
    project_description_for_counts = project_description.fillna("")
    frame["description_word_count"] = (
        description_for_counts.str.split().str.len().astype("float64")
    )
    frame["description_char_count"] = description_for_counts.str.len().astype("float64")
    frame["project_description_word_count"] = (
        project_description_for_counts.str.split().str.len().astype("float64")
    )
    frame["project_description_char_count"] = (
        project_description_for_counts.str.len().astype("float64")
    )
    frame["spec_number_count"] = description_for_counts.str.count(
        r"\d+(?:\.\d+)?"
    ).astype("float64")
    frame["has_measurement_spec"] = description_for_counts.str.contains(
        MEASUREMENT_SPEC_PATTERN, regex=True, na=False
    ).astype("float64")
    frame["item_family"] = derive_item_family(description)
    frame["project_family"] = derive_project_family(project_description)
    frame["item_code_prefix"] = normalize_item_code_prefix(frame["agency_item_code"])
    frame["is_lump_sum"] = (
        frame["unit_normalized"].astype("string").str.upper().eq("LS").astype("float64")
    )
    frame["is_each_unit"] = (
        frame["unit_normalized"]
        .astype("string")
        .str.upper()
        .eq("EACH")
        .astype("float64")
    )
    frame["is_quantity_one"] = frame["quantity"].eq(1).astype("float64")
    frame["is_low_quantity"] = frame["quantity"].le(5).astype("float64")
    frame["is_high_quantity"] = frame["quantity"].ge(10_000).astype("float64")
    frame["item_has_mobilization"] = description_for_counts.str.contains(
        r"\bMOBILI[ZS]ATION\b|\bMOB\b", regex=True, na=False
    ).astype("float64")
    frame["item_has_removal"] = description_for_counts.str.contains(
        r"\b(?:REMOVE|REMOVAL|SALVAGE|DISPOSE)\b", regex=True, na=False
    ).astype("float64")
    frame["item_has_maintenance"] = description_for_counts.str.contains(
        r"\b(?:MAINT|REPAIR|PATCH|PRESERV|REHAB)\b", regex=True, na=False
    ).astype("float64")
    frame["item_has_structure"] = description_for_counts.str.contains(
        r"\b(?:BRIDGE|STRUCTURE|WALL|VAULT|BEAM|DECK)\b", regex=True, na=False
    ).astype("float64")
    frame["item_has_system"] = description_for_counts.str.contains(
        r"\b(?:SYSTEM|SYS|VAULT|CONTROLLER|CONTROL|PUMP|LIGHTING)\b",
        regex=True,
        na=False,
    ).astype("float64")
    frame["item_has_electrical"] = description_for_counts.str.contains(
        r"\b(?:ELECTRIC|ELECTRICAL|LIGHTING|CONDUIT|VFD|MOTOR|MCC)\b",
        regex=True,
        na=False,
    ).astype("float64")
    frame["item_has_water"] = description_for_counts.str.contains(
        r"\b(?:WATER|MAIN|IRRIGATION|DRAINAGE|CHANNEL)\b", regex=True, na=False
    ).astype("float64")
    frame["item_has_painting"] = description_for_counts.str.contains(
        r"\b(?:PAINT|CLEAN AND PAINT|CLEAN & PAINT)\b", regex=True, na=False
    ).astype("float64")
    frame["item_has_project_scale_keyword"] = (
        frame["item_has_mobilization"].eq(1)
        | frame["item_has_system"].eq(1)
        | frame["item_has_electrical"].eq(1)
        | frame["item_has_water"].eq(1)
        | frame["item_has_painting"].eq(1)
    ).astype("float64")
    frame["is_lump_sum_or_mobilization"] = (
        frame["is_lump_sum"].eq(1) | frame["item_has_mobilization"].eq(1)
    ).astype("float64")
    frame = add_default_project_scope_features(frame)
    frame = add_market_index_features(frame)

    for column in CATEGORICAL_FEATURES:
        normalized = normalize_text(frame[column])
        if column in UPPERCASE_CATEGORICAL_FEATURES:
            normalized = normalized.str.upper()
        frame[column] = normalized.fillna("UNKNOWN")

    return frame


def add_default_project_scope_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    quantity = frame["quantity"].fillna(0).clip(lower=0)
    project_total_cost = pd.to_numeric(
        frame.get("estimated_total_project_cost", pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    ).clip(lower=0)
    defaults = {
        "project_scope_item_count": 1.0,
        "project_scope_distinct_item_count": 1.0,
        "project_scope_distinct_unit_count": 1.0,
        "project_scope_total_quantity": quantity,
        "project_scope_total_log_quantity": np.log1p(quantity),
        "project_scope_lump_sum_item_count": frame["is_lump_sum"].fillna(0),
        "project_scope_mobilization_item_count": frame["item_has_mobilization"].fillna(
            0
        ),
        "project_scope_each_item_count": frame["is_each_unit"].fillna(0),
        "project_scope_high_quantity_item_count": frame["is_high_quantity"].fillna(0),
        "project_scope_same_family_item_count": 1.0,
        "project_scope_same_unit_item_count": 1.0,
        "project_total_cost": project_total_cost,
        "log_project_total_cost": np.log1p(project_total_cost.fillna(0)),
    }
    for column, value in defaults.items():
        frame[column] = value
    return frame


def add_project_scope_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if frame.empty:
        return add_default_project_scope_features(frame)

    frame["_project_scope_key"] = project_scope_key(frame)
    quantity = frame["quantity"].fillna(0).clip(lower=0)
    frame["_project_scope_log_quantity"] = np.log1p(quantity)
    frame["_project_scope_line_amount"] = (
        (quantity * frame["unit_price"].fillna(0).clip(lower=0))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    grouped = frame.groupby("_project_scope_key", observed=False)
    frame["project_scope_item_count"] = (
        grouped["agency_item_code"].transform("size").astype("float64")
    )
    frame["project_scope_distinct_item_count"] = (
        grouped["agency_item_code"].transform("nunique").astype("float64")
    )
    frame["project_scope_distinct_unit_count"] = (
        grouped["unit_normalized"].transform("nunique").astype("float64")
    )
    frame["project_scope_total_quantity"] = (
        grouped["quantity"].transform("sum").astype("float64")
    )
    frame["project_scope_total_log_quantity"] = (
        grouped["_project_scope_log_quantity"].transform("sum").astype("float64")
    )
    frame["project_scope_lump_sum_item_count"] = (
        grouped["is_lump_sum"].transform("sum").astype("float64")
    )
    frame["project_scope_mobilization_item_count"] = (
        grouped["item_has_mobilization"].transform("sum").astype("float64")
    )
    frame["project_scope_each_item_count"] = (
        grouped["is_each_unit"].transform("sum").astype("float64")
    )
    frame["project_scope_high_quantity_item_count"] = (
        grouped["is_high_quantity"].transform("sum").astype("float64")
    )
    frame["project_total_cost"] = (
        grouped["_project_scope_line_amount"].transform("sum").astype("float64")
    )
    frame["log_project_total_cost"] = np.log1p(
        frame["project_total_cost"].clip(lower=0)
    ).astype("float64")

    family_keys = (
        frame["_project_scope_key"] + "|" + frame["item_family"].astype("string")
    )
    unit_keys = (
        frame["_project_scope_key"] + "|" + frame["unit_normalized"].astype("string")
    )
    frame["project_scope_same_family_item_count"] = family_keys.map(
        family_keys.value_counts()
    ).astype("float64")
    frame["project_scope_same_unit_item_count"] = unit_keys.map(
        unit_keys.value_counts()
    ).astype("float64")

    return frame.drop(
        columns=[
            "_project_scope_key",
            "_project_scope_log_quantity",
            "_project_scope_line_amount",
        ]
    )


def project_scope_key(frame: pd.DataFrame) -> pd.Series:
    source = normalize_text(frame["source_agency"]).fillna("UNKNOWN")
    contract = normalize_text(frame["contract_id"])
    project = normalize_text(frame["project_number"])
    job = normalize_text(frame["job_number"])
    fallback = (
        normalize_text(frame["letting_date"]).fillna("UNKNOWN")
        + "|"
        + normalize_text(frame["district"]).fillna("UNKNOWN")
        + "|"
        + normalize_text(frame["project_description"]).fillna("UNKNOWN")
    )
    identifier = contract.fillna(project).fillna(job).fillna(fallback)
    return (source + "|" + identifier).astype("string")


def derive_effective_date(frame: pd.DataFrame) -> pd.Series:
    letting_date = pd.to_datetime(frame["letting_date"], errors="coerce")

    period_text = (
        frame["source_period_month"]
        .astype("string")
        .str.extract(r"(\d{4}-\d{2})", expand=False)
    )
    period_date = pd.to_datetime(period_text + "-01", errors="coerce")

    year = pd.to_numeric(frame["bid_year"], errors="coerce")
    quarter = (
        frame["bid_quarter"]
        .astype("string")
        .str.extract(r"([1-4])", expand=False)
        .astype("float64")
    )
    fallback_month = ((quarter.fillna(1) - 1) * 3 + 1).astype("float64")
    fallback_date = pd.to_datetime(
        {"year": year, "month": fallback_month, "day": 1},
        errors="coerce",
    )

    return letting_date.fillna(period_date).fillna(fallback_date)


def derive_item_family(description: pd.Series) -> pd.Series:
    family = pd.Series("other", index=description.index, dtype="string")
    for family_name, pattern in ITEM_FAMILY_PATTERNS:
        unmatched = family.eq("other")
        matches = description.str.contains(pattern, regex=True, na=False)
        family = family.mask(unmatched & matches, family_name)
    return family


def derive_project_family(description: pd.Series) -> pd.Series:
    family = pd.Series("other", index=description.index, dtype="string")
    for family_name, pattern in PROJECT_FAMILY_PATTERNS:
        unmatched = family.eq("other")
        matches = description.str.contains(pattern, regex=True, na=False)
        family = family.mask(unmatched & matches, family_name)
    return family


def normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace(r"[\r\n\t]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    )


def normalize_item_code_prefix(series: pd.Series) -> pd.Series:
    text = normalize_text(series).str.upper()
    return text.str.extract(r"([A-Z0-9]{1,4})", expand=False).fillna("UNKNOWN")


def chronological_train_test_split(
    frame: pd.DataFrame,
    test_fraction: float = 0.2,
    cutoff_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    ordered = frame.sort_values("effective_date").reset_index(drop=True)
    if cutoff_date:
        cutoff = pd.Timestamp(cutoff_date)
        train = ordered[ordered["effective_date"].lt(cutoff)]
        test = ordered[ordered["effective_date"].ge(cutoff)]
    else:
        split_at = max(1, int(len(ordered) * (1 - test_fraction)))
        split_at = min(split_at, len(ordered) - 1)
        train = ordered.iloc[:split_at]
        test = ordered.iloc[split_at:]

    if train.empty or test.empty:
        raise ValueError("Time-based split produced an empty train or test set.")

    return train.reset_index(drop=True), test.reset_index(drop=True)


def format_date_range(frame: pd.DataFrame) -> dict[str, str]:
    return {
        "min": frame["effective_date"].min().date().isoformat(),
        "max": frame["effective_date"].max().date().isoformat(),
    }


def as_jsonable(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    return value
