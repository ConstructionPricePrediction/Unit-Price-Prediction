from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from prediction.features import add_model_features
from prediction.predict_unit_price import (
    METADATA_PATH,
    MODEL_PATH,
    load_metadata,
    prediction_range,
)

from orchestrator.nearby import nearby_locations

from orchestrator.units import (
    ItemUnitIndex,
    normalize_state,
    normalize_unit,
    resolve_unit,
    state_info,
)


MIN_ITEM_SIMILARITY = 0.35


NARROW_ITEM_SIMILARITY = 0.9

DOMINANT_UNIT_SHARE = 0.7


PRICE_BAND_DIVERGENCE_FACTOR = 3.0
NEARBY_CANDIDATE_LIMIT = 6
NEARBY_RESULT_LIMIT = 5
OFF_TOPIC_REPLY = (
    "I predict unit prices for state DOT highway construction bid items when you "
    "provide the state, item, quantity, project location, and letting date."
)
NEARBY_COST_WARNING = (
    "These are unit-price model predictions only. Moving, delivery, mobilization, "
    "taxes, availability, and other sourcing costs are not included. Nearby areas "
    "are selected using approximate DOT district or region reference points, not "
    "supplier locations."
)


def _fmt_qty(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _quantity_prompt(unit: str | None, stats: Any | None) -> str:
    unit_hint = f" in {unit}" if unit else ""
    question = f"What quantity{unit_hint} do you need priced?"
    if stats is not None and _has_quantity_range(stats):
        question += (
            f" For context, comparable historical bids span "
            f"{_fmt_qty(stats.qty_min)} to {_fmt_qty(stats.qty_max)} {unit}, "
            "but you can enter any positive amount."
        )
    return question


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _band_divergence_warning(price: float, stats: Any, unit: str) -> str | None:
    if stats is None or not np.isfinite(price) or price <= 0:
        return None
    low, high = stats.price_p25, stats.price_p75
    if not (np.isfinite(low) and np.isfinite(high)) or low <= 0:
        return None

    if price > high * PRICE_BAND_DIVERGENCE_FACTOR:
        direction = "far above"
    elif price < low / PRICE_BAND_DIVERGENCE_FACTOR:
        direction = "far below"
    else:
        return None

    return (
        f"The model's estimate is {direction} the {_money(low)}-{_money(high)} per "
        f"{unit} range this item has actually been bid at ({stats.count:,} historical "
        "bids). Treat the typical awarded price as the more reliable figure."
    )


def _has_quantity_range(stats: Any) -> bool:
    return (
        np.isfinite(stats.qty_min)
        and np.isfinite(stats.qty_max)
        and stats.qty_min > 0
        and stats.qty_max >= stats.qty_min
    )


def _has_price_band(stats: Any) -> bool:
    if stats is None:
        return False
    low, median, high = stats.price_p25, stats.price_p50, stats.price_p75
    return (
        np.isfinite(low)
        and np.isfinite(median)
        and np.isfinite(high)
        and 0 < low <= median <= high
    )


def _quantity_coverage_warning(
    quantity: float,
    stats: Any,
    unit: str,
) -> str:
    direction = "below" if quantity < stats.qty_min else "above"
    return (
        f"{_fmt_qty(quantity)} {unit} is {direction} the "
        f"{_fmt_qty(stats.qty_min)}-{_fmt_qty(stats.qty_max)} {unit} quantity span "
        f"in {stats.count:,} comparable historical bids. The model was not "
        "extrapolated; this is an unadjusted historical planning benchmark, "
        "not a quantity- or letting-date-specific model estimate."
    )


@dataclass
class Decision:
    action: str
    slots: dict[str, Any]
    followup_slot: str | None = None
    question: str | None = None
    reason: str | None = None
    assumption: str | None = None
    unit_price: float | None = None
    low_estimate: float | None = None
    high_estimate: float | None = None
    unit: str | None = None
    quantity: float | None = None
    matched_item: str | None = None
    state: str | None = None
    state_name: str | None = None
    location: str | None = None
    location_label: str | None = None

    typical_low: float | None = None
    typical_median: float | None = None
    typical_high: float | None = None
    qty_min: float | None = None
    qty_max: float | None = None
    warning: str | None = None
    estimate_basis: str = "model"
    help_url: str | None = None
    help_label: str | None = None
    notes: list[str] = field(default_factory=list)


class Pricer:
    def __init__(
        self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH
    ) -> None:
        self.model = joblib.load(model_path)
        self.metadata = load_metadata(metadata_path)

    def predict(self, payload: dict[str, Any]) -> dict[str, float]:
        frame = add_model_features(pd.DataFrame([payload]))
        prediction = float(np.maximum(self.model.predict(frame)[0], 0.0))
        low, high = prediction_range(prediction, self.metadata)
        return {
            "predicted_unit_price": round(prediction, 2),
            "low_estimate": round(low, 2),
            "high_estimate": round(high, 2),
        }


class Orchestrator:
    def __init__(
        self,
        extractor,
        unit_index: ItemUnitIndex | None = None,
        pricer: Pricer | None = None,
        default_state: str | None = None,
    ) -> None:
        self.extractor = extractor
        self.unit_index = unit_index or ItemUnitIndex.load_or_build()
        self.pricer = pricer or Pricer()

        self.default_state = normalize_state(default_state)

    def handle_query(self, query: str) -> Decision:
        slots = self.extractor.extract(query)
        return self.decide(slots)

    def handle_followup(self, decision: Decision, answer: str) -> Decision:
        slots = self.extractor.merge(decision.slots, decision.question or "", answer)
        return self.decide(slots)

    def can_compare_nearby(self, decision: Decision) -> bool:
        if (
            decision.action != "estimate"
            or decision.estimate_basis != "model"
            or decision.unit_price is None
            or not decision.state
            or not decision.location
            or not decision.matched_item
            or not decision.unit
            or decision.quantity is None
            or not (decision.slots or {}).get("letting_date")
        ):
            return False
        info = state_info(decision.state)
        return bool(
            info
            and info.loc_field
            and nearby_locations(decision.state, decision.location, 1)
        )

    def cheaper_nearby_prices(self, decision: Decision) -> dict[str, Any]:
        if not self.can_compare_nearby(decision):
            raise ValueError(
                "This estimate cannot be compared across nearby locations."
            )

        info = state_info(decision.state)
        assert info is not None and info.loc_field is not None
        stats = self.unit_index.stats_for(
            decision.matched_item, info.agency, decision.unit
        )
        letting_month = (decision.slots or {}).get("letting_date")
        if stats is None or not letting_month:
            raise ValueError("The original pricing inputs are incomplete.")

        base_payload = {
            "source_agency": info.agency,
            "source_state": info.code,
            "item_description_clean": decision.matched_item,
            "agency_item_code": stats.agency_item_code,
            "quantity": decision.quantity,
            "unit_normalized": decision.unit,
            "letting_date": f"{letting_month}-01",
        }
        candidates = nearby_locations(
            info.code, decision.location, NEARBY_CANDIDATE_LIMIT
        )
        alternatives: list[dict[str, Any]] = []
        for location in candidates:
            payload = {**base_payload, info.loc_field: location}
            result = self.pricer.predict(payload)
            price = result["predicted_unit_price"]
            if price >= decision.unit_price:
                continue
            savings_per_unit = round(decision.unit_price - price, 2)
            total = (
                round(price * decision.quantity, 2)
                if decision.quantity is not None
                else None
            )
            total_savings = (
                round(savings_per_unit * decision.quantity, 2)
                if decision.quantity is not None
                else None
            )
            alternatives.append(
                {
                    "location": location,
                    "location_label": info.loc_label,
                    "unit_price": price,
                    "low_estimate": result["low_estimate"],
                    "high_estimate": result["high_estimate"],
                    "unit": decision.unit,
                    "total": total,
                    "savings_per_unit": savings_per_unit,
                    "total_savings_before_moving_costs": total_savings,
                    "savings_percent": round(
                        savings_per_unit / decision.unit_price * 100, 1
                    ),
                }
            )

        alternatives.sort(key=lambda row: row["unit_price"])
        return {
            "origin_location": decision.location,
            "location_label": info.loc_label,
            "warning": NEARBY_COST_WARNING,
            "alternatives": alternatives[:NEARBY_RESULT_LIMIT],
        }

    def decide(self, slots: dict[str, Any]) -> Decision:
        if not slots.get("in_scope"):
            return Decision(
                action="refuse",
                slots=slots,
                reason=slots.get("scope_reason")
                or "This is outside state DOT highway construction bid items.",
            )

        state_code = normalize_state(slots.get("state")) or self.default_state
        info = state_info(state_code)
        if info is None:
            return Decision(
                action="clarify",
                slots=slots,
                followup_slot="state",
                question=(
                    "Which state is the project in? I can price highway bid items for "
                    "Texas, Kansas, Minnesota, Oregon, or Washington."
                ),
            )
        agency = info.agency

        def state_fields(**kwargs: Any) -> dict[str, Any]:
            return {
                "state": info.code,
                "state_name": info.name,
                "location_label": info.loc_label,
                **kwargs,
            }

        description = slots.get("item_description")
        if not description:
            return Decision(
                action="clarify",
                slots=slots,
                followup_slot="item",
                question=f"Which {info.name} bid item do you need a price for?",
                **state_fields(),
            )

        matched, similarity = self.unit_index.match(description, agency)
        if matched is None or similarity < MIN_ITEM_SIMILARITY:
            return Decision(
                action="refuse",
                slots=slots,
                reason=(
                    f"'{description}' does not match any item in {info.name} ({agency}) "
                    "bid history, so there is no awarded-price basis for an estimate."
                ),
                **state_fields(),
            )

        if (
            not slots.get("item_is_specific", True)
            and similarity < NARROW_ITEM_SIMILARITY
        ):
            candidates = self.unit_index.candidates(description, agency, 3)
            if len(candidates) >= 2:
                examples = "; ".join(candidates)
                return Decision(
                    action="clarify",
                    slots=slots,
                    followup_slot="item",
                    question=(
                        f"“{description}” could be several {info.name} items. "
                        f"Which did you mean — for example: {examples}?"
                    ),
                    matched_item=matched,
                    **state_fields(),
                )

        unit_shares = self.unit_index.unit_shares(matched, agency)
        bid_unit = unit_shares[0][0] if unit_shares else None
        notes: list[str] = []
        if similarity < 0.999 or not slots.get("item_is_specific", True):
            notes.append(f"assumed item: {matched}")

        if slots.get("quantity") is None:
            stated_unit = normalize_unit(slots.get("unit"))
            range_unit = (
                stated_unit
                if stated_unit in {unit for unit, share in unit_shares if share >= 0.1}
                else bid_unit
            )
            range_stats = (
                self.unit_index.stats_for(matched, agency, range_unit)
                if range_unit
                else None
            )
            if range_stats is None or not _has_quantity_range(range_stats):
                return Decision(
                    action="refuse",
                    slots=slots,
                    reason=(
                        f"There is no verified historical quantity range for "
                        f"{matched}, so the model cannot safely price it."
                    ),
                    matched_item=matched,
                    unit=range_unit,
                    **state_fields(),
                )
            return Decision(
                action="clarify",
                slots=slots,
                followup_slot="quantity",
                question=_quantity_prompt(range_unit, range_stats),
                matched_item=matched,
                unit=range_unit,
                qty_min=range_stats.qty_min
                if range_stats and _has_quantity_range(range_stats)
                else None,
                qty_max=range_stats.qty_max
                if range_stats and _has_quantity_range(range_stats)
                else None,
                **state_fields(),
            )

        location_value = None
        if info.loc_field:
            location_value = slots.get(info.loc_field)
            if not location_value:
                examples = ", ".join(info.locations[:6]) if info.locations else ""
                hint = f" For example: {examples}." if examples else ""
                return Decision(
                    action="clarify",
                    slots=slots,
                    followup_slot=info.loc_field,
                    question=f"Which {info.name} {info.loc_label} is the project in?{hint}",
                    matched_item=matched,
                    **state_fields(),
                )

        stated_unit = normalize_unit(slots.get("unit"))
        quantity = float(slots["quantity"])

        accepted_units = {unit for unit, share in unit_shares if share >= 0.1}
        if stated_unit is not None and stated_unit in accepted_units:
            final_quantity, final_unit = quantity, stated_unit
        else:
            if (
                stated_unit is None
                and unit_shares
                and unit_shares[0][1] < DOMINANT_UNIT_SHARE
            ):
                candidates = ", ".join(unit for unit, _ in unit_shares[:3])
                return Decision(
                    action="clarify",
                    slots=slots,
                    followup_slot="unit",
                    question=f"What unit is the quantity in? This item is bid in: {candidates}.",
                    matched_item=matched,
                    **state_fields(),
                )
            resolution = resolve_unit(quantity, stated_unit, bid_unit)
            if resolution.status in ("ask", "assumption"):
                return Decision(
                    action="clarify",
                    slots=slots,
                    followup_slot="unit",
                    question=resolution.question,
                    matched_item=matched,
                    **state_fields(),
                )
            final_quantity, final_unit = resolution.quantity, resolution.unit
            if resolution.assumption:
                notes.append(resolution.assumption)

        stats = self.unit_index.stats_for(matched, agency, final_unit)
        if stats is None or not _has_quantity_range(stats):
            return Decision(
                action="refuse",
                slots=slots,
                reason=(
                    f"There is no verified historical quantity range for "
                    f"{matched} in {final_unit}, so the model cannot safely price it."
                ),
                matched_item=matched,
                unit=final_unit,
                quantity=final_quantity,
                location=location_value,
                **state_fields(),
            )
        quantity_outside_coverage = (
            final_quantity < stats.qty_min or final_quantity > stats.qty_max
        )

        if quantity_outside_coverage:
            if not _has_price_band(stats):
                return Decision(
                    action="refuse",
                    slots=slots,
                    reason=(
                        f"There is no verified historical awarded-price range for "
                        f"{matched} in {final_unit}, so a planning benchmark cannot "
                        "be calculated safely."
                    ),
                    matched_item=matched,
                    unit=final_unit,
                    quantity=final_quantity,
                    location=location_value,
                    qty_min=stats.qty_min,
                    qty_max=stats.qty_max,
                    **state_fields(),
                )

            return Decision(
                action="estimate",
                slots=slots,
                unit_price=round(float(stats.price_p50), 2),
                low_estimate=round(float(stats.price_p25), 2),
                high_estimate=round(float(stats.price_p75), 2),
                unit=final_unit,
                quantity=final_quantity,
                assumption="; ".join(notes) if notes else None,
                matched_item=matched,
                location=location_value,
                typical_low=float(stats.price_p25),
                typical_median=float(stats.price_p50),
                typical_high=float(stats.price_p75),
                qty_min=stats.qty_min,
                qty_max=stats.qty_max,
                warning=_quantity_coverage_warning(final_quantity, stats, final_unit),
                estimate_basis="historical_planning",
                **state_fields(),
                notes=notes,
            )

        letting_month = slots.get("letting_date")
        if not letting_month:
            return Decision(
                action="clarify",
                slots=slots,
                followup_slot="letting_date",
                question="What letting or bid month and year should I use?",
                matched_item=matched,
                location=location_value,
                **state_fields(),
            )

        payload = {
            "source_agency": agency,
            "source_state": info.code,
            "item_description_clean": matched,
            "agency_item_code": stats.agency_item_code,
            "quantity": final_quantity,
            "unit_normalized": final_unit,
            "county": slots.get("county"),
            "letting_date": f"{letting_month}-01",
        }
        if info.loc_field and location_value:
            payload[info.loc_field] = location_value
        payload = {key: value for key, value in payload.items() if value is not None}
        result = self.pricer.predict(payload)

        typical_low = typical_median = typical_high = None
        qty_min = qty_max = None
        if stats is not None:
            typical_low, typical_median, typical_high = (
                stats.price_p25,
                stats.price_p50,
                stats.price_p75,
            )
            qty_min, qty_max = stats.qty_min, stats.qty_max

        return Decision(
            action="estimate",
            slots=slots,
            unit_price=result["predicted_unit_price"],
            low_estimate=result["low_estimate"],
            high_estimate=result["high_estimate"],
            unit=final_unit,
            quantity=final_quantity,
            assumption="; ".join(notes) if notes else None,
            matched_item=matched,
            location=location_value,
            typical_low=typical_low,
            typical_median=typical_median,
            typical_high=typical_high,
            qty_min=qty_min,
            qty_max=qty_max,
            warning=_band_divergence_warning(
                result["predicted_unit_price"], stats, final_unit
            ),
            **state_fields(),
            notes=notes,
        )
