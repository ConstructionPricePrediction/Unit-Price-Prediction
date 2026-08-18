from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from prediction.features import add_model_features


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(
    os.environ.get(
        "PRICE_MODEL_PATH",
        REPO_ROOT / "prediction" / "artifacts" / "unit_price_model.joblib",
    )
)
METADATA_PATH = Path(
    os.environ.get(
        "PRICE_METADATA_PATH",
        REPO_ROOT / "prediction" / "artifacts" / "metadata.json",
    )
)


@dataclass(frozen=True)
class PredictionRequest:
    item_description_clean: str
    quantity: float
    unit_normalized: str
    letting_date: str
    source_agency: str = "TXDOT"
    source_state: str = "TX"
    district: str | None = None
    region: str | None = None
    county: str | None = None
    agency_item_code: str | None = None
    project_description: str | None = None
    estimated_total_project_cost: float | None = None

    def as_payload(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in {
                "source_agency": self.source_agency,
                "source_state": self.source_state,
                "district": self.district,
                "region": self.region,
                "county": self.county,
                "agency_item_code": self.agency_item_code,
                "item_description_clean": self.item_description_clean,
                "project_description": self.project_description,
                "quantity": self.quantity,
                "unit_normalized": self.unit_normalized,
                "letting_date": self.letting_date,
                "estimated_total_project_cost": self.estimated_total_project_cost,
            }.items()
            if value is not None
        }


DEFAULT_REQUEST = PredictionRequest(
    item_description_clean="HOT MIX ASPHALT",
    quantity=1_200,
    unit_normalized="TON",
    letting_date="2026-07-01",
    district="Dallas",
    estimated_total_project_cost=None,
)


def main() -> None:
    result = predict_unit_price(prediction_request_from_args(parse_args()))
    print(json.dumps(result, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict a construction bid item unit price."
    )
    parser.add_argument("--item-description", required=True)
    parser.add_argument("--quantity", type=float, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--agency", default=DEFAULT_REQUEST.source_agency)
    parser.add_argument("--state", default=DEFAULT_REQUEST.source_state)
    parser.add_argument("--district", default=DEFAULT_REQUEST.district)
    parser.add_argument("--region")
    parser.add_argument("--county")
    parser.add_argument("--agency-item-code")
    parser.add_argument("--project-description")
    parser.add_argument("--letting-date", required=True)
    parser.add_argument(
        "--estimated-total-project-cost",
        type=float,
        default=DEFAULT_REQUEST.estimated_total_project_cost,
        help="User's estimated total project cost. Used by mobilization percentage models.",
    )
    return parser.parse_args()


def prediction_request_from_args(args: argparse.Namespace) -> PredictionRequest:
    return PredictionRequest(
        item_description_clean=args.item_description,
        quantity=args.quantity,
        unit_normalized=args.unit,
        letting_date=args.letting_date,
        source_agency=args.agency,
        source_state=args.state,
        district=args.district,
        region=args.region,
        county=args.county,
        agency_item_code=args.agency_item_code,
        project_description=args.project_description,
        estimated_total_project_cost=args.estimated_total_project_cost,
    )


def predict_unit_price(
    request: PredictionRequest | dict[str, Any],
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, Any]:
    model = joblib.load(model_path)
    metadata = load_metadata(metadata_path)
    payload = (
        request.as_payload()
        if isinstance(request, PredictionRequest)
        else dict(request)
    )
    validate_payload(payload)
    frame = add_model_features(pd.DataFrame([payload]))
    prediction = float(np.maximum(model.predict(frame)[0], 0.0))
    low, high = prediction_range(prediction, metadata)

    return {
        "predicted_unit_price": round(prediction, 2),
        "low_estimate": round(low, 2),
        "high_estimate": round(high, 2),
        "confidence": metadata.get("confidence_hint", "Unknown"),
        "unit": frame["unit_normalized"].iloc[0],
        "item_category": frame["item_family"].iloc[0],
        "estimated_total_project_cost": none_or_round(
            frame["project_total_cost"].iloc[0], 2
        ),
    }


def validate_payload(payload: dict[str, Any]) -> None:
    missing = [
        field
        for field in (
            "item_description_clean",
            "quantity",
            "unit_normalized",
            "letting_date",
        )
        if payload.get(field) in (None, "")
    ]
    if missing:
        raise ValueError(f"Missing required prediction fields: {', '.join(missing)}")


def load_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def none_or_round(value: Any, ndigits: int) -> float | None:
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0:
        return None
    return round(parsed, ndigits)


def prediction_range(
    prediction: float, metadata: dict[str, Any]
) -> tuple[float, float]:
    interval = metadata.get("prediction_interval") or {}
    low_residual = float(interval.get("low_log_residual", -0.25))
    high_residual = float(interval.get("high_log_residual", 0.25))
    log_prediction = np.log1p(max(prediction, 0.0))
    low = float(max(np.expm1(log_prediction + low_residual), 0.0))
    high = float(max(np.expm1(log_prediction + high_residual), low))
    return low, high


if __name__ == "__main__":
    main()
