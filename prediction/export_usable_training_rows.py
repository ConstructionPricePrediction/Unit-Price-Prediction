from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prediction.features import (
    DEFAULT_PRICE_KINDS,
    format_date_range,
    limit_training_rows,
    load_processed_data,
    prepare_training_frame,
)
from prediction.training_config import DEFAULT_CONFIG, DEFAULT_USABLE_ROWS_PATH


DEFAULT_SUMMARY_PATH = Path("prediction/artifacts/usable_training_rows_summary.json")
FIRST_COLUMNS = [
    "effective_date",
    "source_agency",
    "source_state",
    "district",
    "region",
    "county",
    "project_number",
    "contract_id",
    "job_number",
    "agency_item_code",
    "item_description_clean",
    "project_description_clean",
    "item_family",
    "project_family",
    "quantity",
    "project_total_cost",
    "material_cost_index",
    "quantity_bucket",
    "unit_normalized",
    "price_kind",
    "unit_price",
]


def main() -> None:
    args = parse_args()
    output_path = args.output
    summary_path = args.summary
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    raw = load_processed_data(
        data_root=args.data_root,
        agencies=args.agencies,
        max_rows_per_file=args.max_rows_per_file,
    )
    usable = prepare_training_frame(
        raw,
        price_kinds=args.price_kinds,
        min_unit_price=args.min_unit_price,
        max_unit_price=args.max_unit_price,
    )
    usable = limit_training_rows(usable, args.max_training_rows)
    usable = usable[ordered_columns(usable)]

    usable.to_csv(output_path, index=False)
    summary = usable_rows_summary(raw, usable)
    write_json(summary_path, summary)

    print(
        json.dumps(
            {
                "loaded_rows": len(raw),
                "usable_rows": len(usable),
                "usable_rows_csv": str(output_path),
                "summary_json": str(summary_path),
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export every row that passes the unit-price training filter.",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_CONFIG.data_root)
    parser.add_argument("--output", type=Path, default=DEFAULT_USABLE_ROWS_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--max-rows-per-file", type=positive_int)
    parser.add_argument("--max-training-rows", type=positive_int)
    parser.add_argument(
        "--agencies",
        type=split_csv_arg,
        help="Comma-separated agencies, e.g. TXDOT,KDOT.",
    )
    parser.add_argument(
        "--price-kinds",
        type=split_csv_arg,
        default=DEFAULT_PRICE_KINDS,
        help="Comma-separated price kinds. Defaults to awarded_bid,low_bid.",
    )
    parser.add_argument(
        "--min-unit-price", type=float, default=DEFAULT_CONFIG.min_unit_price
    )
    parser.add_argument(
        "--max-unit-price", type=float, default=DEFAULT_CONFIG.max_unit_price
    )
    return parser.parse_args()


def ordered_columns(frame: pd.DataFrame) -> list[str]:
    first = [column for column in FIRST_COLUMNS if column in frame.columns]
    remaining = [column for column in frame.columns if column not in first]
    return first + remaining


def usable_rows_summary(raw: pd.DataFrame, usable: pd.DataFrame) -> dict[str, Any]:
    return {
        "loaded_rows": len(raw),
        "usable_rows": len(usable),
        "usable_fraction": safe_ratio(len(usable), len(raw)),
        "date_range": format_date_range(usable)
        if len(usable)
        else {"min": None, "max": None},
        "by_agency": grouped_counts(usable, ["source_agency"]),
        "by_agency_price_kind": grouped_counts(usable, ["source_agency", "price_kind"]),
        "by_unit": grouped_counts(usable, ["unit_normalized"], limit=50),
        "by_item_family": grouped_counts(usable, ["item_family"]),
        "by_project_family": grouped_counts(usable, ["project_family"]),
    }


def grouped_counts(
    frame: pd.DataFrame, columns: list[str], limit: int | None = None
) -> list[dict[str, Any]]:
    if frame.empty:
        return []

    grouped = (
        frame.groupby(columns, observed=False)
        .size()
        .reset_index(name="rows")
        .sort_values("rows", ascending=False)
    )
    if limit is not None:
        grouped = grouped.head(limit)
    return grouped.to_dict(orient="records")


def safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def split_csv_arg(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    return tuple(piece.strip() for piece in value.split(",") if piece.strip())


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=as_jsonable)
        handle.write("\n")


def as_jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


if __name__ == "__main__":
    main()
