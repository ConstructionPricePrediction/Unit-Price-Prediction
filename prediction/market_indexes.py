from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MARKET_INDEX_PATH = Path(
    os.environ.get(
        "MARKET_INDEX_PATH",
        REPO_ROOT / "data" / "market" / "material_cost_indexes_2020_2025.csv",
    )
)
MATERIAL_COST_INDEX_FEATURE = "material_cost_index"
MARKET_INDEX_FEATURES = [MATERIAL_COST_INDEX_FEATURE]

MARKET_BASE_INDEX_COLUMNS = [
    "market_nhcci_index",
    "market_ppi_construction_inputs_index",
    "market_ppi_asphalt_index",
    "market_ppi_concrete_index",
    "market_ppi_steel_index",
    "market_ppi_diesel_index",
]

ITEM_FAMILY_MARKET_INDEX = {
    "asphalt": "market_ppi_asphalt_index",
    "concrete": "market_ppi_concrete_index",
    "sidewalk": "market_ppi_concrete_index",
    "drainage": "market_ppi_concrete_index",
    "bridge": "market_ppi_steel_index",
    "guardrail": "market_ppi_steel_index",
    "traffic": "market_ppi_steel_index",
    "earthwork": "market_ppi_diesel_index",
}


def add_market_index_features(
    frame: pd.DataFrame,
    index_path: Path = DEFAULT_MARKET_INDEX_PATH,
) -> pd.DataFrame:
    frame = frame.copy()
    if MATERIAL_COST_INDEX_FEATURE in frame.columns:
        provided_index = normalize_material_cost_index(
            frame[MATERIAL_COST_INDEX_FEATURE]
        )
    else:
        provided_index = pd.Series(np.nan, index=frame.index, dtype="float64")

    frame[MATERIAL_COST_INDEX_FEATURE] = provided_index
    missing_mask = frame[MATERIAL_COST_INDEX_FEATURE].isna()
    if missing_mask.any() and Path(index_path).exists():
        historical_index = lookup_historical_material_index(
            frame.loc[missing_mask], index_path
        )
        frame.loc[missing_mask, MATERIAL_COST_INDEX_FEATURE] = historical_index

    frame[MATERIAL_COST_INDEX_FEATURE] = (
        pd.to_numeric(frame[MATERIAL_COST_INDEX_FEATURE], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(1.0)
        .clip(lower=0.01, upper=10.0)
        .astype("float64")
    )
    return frame


def normalize_material_cost_index(values: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(values, errors="coerce").astype("float64")
    return parsed.replace([np.inf, -np.inf], np.nan)


def lookup_historical_material_index(
    frame: pd.DataFrame, index_path: Path
) -> pd.Series:
    defaults = pd.Series(1.0, index=frame.index, dtype="float64")
    if frame.empty:
        return defaults

    indexes = load_market_indexes(index_path)
    if indexes.empty:
        return defaults

    month_column = "_material_cost_index_month"
    lookup_keys = frame[["source_state", "effective_date", "item_family"]].copy()
    lookup_keys[month_column] = (
        pd.to_datetime(lookup_keys["effective_date"], errors="coerce")
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    lookup_keys["source_state"] = (
        lookup_keys["source_state"].astype("string").str.upper().fillna("UNKNOWN")
    )

    exact = indexes.rename(columns={"month": month_column})
    merged = lookup_keys.merge(
        exact,
        how="left",
        on=["source_state", month_column],
    )
    return (
        item_family_market_value(merged)
        .fillna(1.0)
        .astype("float64")
        .set_axis(frame.index)
    )


def load_market_indexes(path: Path) -> pd.DataFrame:
    indexes = pd.read_csv(path, parse_dates=["month"], low_memory=False)
    required = {"month", "source_state"} | set(MARKET_BASE_INDEX_COLUMNS)
    missing = required - set(indexes.columns)
    if missing:
        raise ValueError(
            f"Market index file is missing columns: {', '.join(sorted(missing))}"
        )

    indexes["source_state"] = indexes["source_state"].astype("string").str.upper()
    for column in MARKET_BASE_INDEX_COLUMNS:
        indexes[column] = pd.to_numeric(indexes[column], errors="coerce")
    return indexes.sort_values(["source_state", "month"]).reset_index(drop=True)


def item_family_market_value(frame: pd.DataFrame) -> pd.Series:
    default_column = "market_ppi_construction_inputs_index"
    values = pd.Series(
        frame[default_column].to_numpy(), index=frame.index, dtype="float64"
    )
    families = frame["item_family"].astype("string").str.lower()
    for family, column in ITEM_FAMILY_MARKET_INDEX.items():
        if column in frame.columns:
            values = values.mask(families.eq(family), frame[column])
    return values.astype("float64")
