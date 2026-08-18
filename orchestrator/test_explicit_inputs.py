from __future__ import annotations

import unittest
from types import SimpleNamespace

from orchestrator.api import _build_response
from orchestrator.chat import render
from orchestrator.engine import OFF_TOPIC_REPLY, Decision, Orchestrator
from orchestrator.llm import clean_slots, keep_only_explicit_values
from orchestrator.nearby import nearby_locations
from orchestrator.units import ItemStats


def _parsed_slots(**overrides):
    parsed = {
        "in_scope": True,
        "scope_reason": None,
        "item_description": "dense-graded Type B hot mix asphalt",
        "item_is_specific": True,
        "quantity": None,
        "unit": "TON",
        "state": "TX",
        "district": "Austin",
        "region": None,
        "county": None,
        "letting_date": None,
    }
    parsed.update(overrides)
    return clean_slots(parsed)


class ExplicitInputValidationTests(unittest.TestCase):
    def test_per_ton_does_not_mean_quantity_one(self):
        slots = _parsed_slots(quantity=1, letting_date="2026-07")

        result = keep_only_explicit_values(
            slots,
            "What does dense-graded Type B hot mix asphalt cost per ton in the Austin district?",
        )

        self.assertIsNone(result["quantity"])
        self.assertIsNone(result["letting_date"])
        self.assertEqual(result["unit"], "TON")

    def test_item_type_number_does_not_become_quantity(self):
        slots = _parsed_slots(
            item_description="Type 1 ADA curb ramps",
            quantity=1,
            unit="EACH",
        )

        result = keep_only_explicit_values(
            slots,
            "What is the unit price for Type 1 ADA curb ramps per each?",
        )

        self.assertIsNone(result["quantity"])

    def test_explicit_quantity_and_letting_date_are_kept(self):
        slots = _parsed_slots(quantity=1_200, letting_date="2026-05")

        result = keep_only_explicit_values(
            slots,
            "Price 1,200 tons of asphalt for a May 2026 letting.",
        )

        self.assertEqual(result["quantity"], 1_200)
        self.assertEqual(result["letting_date"], "2026-05")

    def test_quantity_followup_accepts_a_bare_number(self):
        previous = _parsed_slots()
        merged = _parsed_slots(quantity=500)

        result = keep_only_explicit_values(
            merged,
            "500",
            previous=previous,
            quantity_followup=True,
        )

        self.assertEqual(result["quantity"], 500)


class _FakeIndex:
    def match(self, description, agency):
        return "D-GR HMA TY-B PG70-22", 1.0

    def unit_shares(self, description, agency):
        return [("TON", 1.0)]

    def stats_for(self, description, agency, unit):
        return ItemStats(
            count=28,
            price_p25=144.225,
            price_p50=205.0,
            price_p75=290.0,
            qty_min=4.0,
            qty_max=944.6,
            agency_item_code="341-6069",
        )


class _FakePricer:
    def __init__(self):
        self.calls = []

    def predict(self, payload):
        self.calls.append(payload)
        return {
            "predicted_unit_price": 200.0,
            "low_estimate": 150.0,
            "high_estimate": 250.0,
        }


class _UnexpectedNarrator:
    def narrate(self, kind, facts):
        raise AssertionError("API replies must not invoke the narrator")


class OffTopicResponseTests(unittest.TestCase):
    def setUp(self):
        self.decision = Decision(
            action="refuse",
            slots=_parsed_slots(
                in_scope=False,
                scope_reason="This is not a highway construction bid item.",
                item_description=None,
            ),
            reason="This is not a highway construction bid item.",
        )

    def test_api_explains_the_assistants_unit_price_capability(self):
        payload = _build_response(
            SimpleNamespace(extractor=_UnexpectedNarrator()),
            "test-session",
            self.decision,
            "Who won the game?",
        )

        self.assertEqual(payload["reply"], OFF_TOPIC_REPLY)

    def test_cli_uses_the_same_off_topic_response(self):
        self.assertEqual(render(self.decision), OFF_TOPIC_REPLY)


class RequiredInputTests(unittest.TestCase):
    def setUp(self):
        self.pricer = _FakePricer()
        self.orchestrator = Orchestrator(
            extractor=None,
            unit_index=_FakeIndex(),
            pricer=self.pricer,
        )
        self.slots = _parsed_slots(quantity=100)

    def test_missing_quantity_shows_coverage_without_restricting_input(self):
        self.slots["quantity"] = None

        decision = self.orchestrator.decide(self.slots)

        self.assertEqual(decision.action, "clarify")
        self.assertEqual(decision.followup_slot, "quantity")
        self.assertIn("historical bids span 4 to 944.60 TON", decision.question)
        self.assertIn("any positive amount", decision.question)
        self.assertEqual(self.pricer.calls, [])

    def test_out_of_range_quantity_returns_historical_planning_range(self):
        self.slots["quantity"] = 1

        decision = self.orchestrator.decide(self.slots)

        self.assertEqual(decision.action, "estimate")
        self.assertEqual(decision.estimate_basis, "historical_planning")
        self.assertEqual(decision.unit_price, 205.0)
        self.assertEqual(decision.low_estimate, 144.22)
        self.assertEqual(decision.high_estimate, 290.0)
        self.assertIn("below the 4-944.60 TON quantity span", decision.warning)
        self.assertIn("model was not extrapolated", decision.warning)
        self.assertEqual(self.pricer.calls, [])

    def test_quantity_above_coverage_also_returns_planning_range(self):
        self.slots["quantity"] = 2_000
        self.slots["letting_date"] = "2026-05"

        decision = self.orchestrator.decide(self.slots)

        self.assertEqual(decision.action, "estimate")
        self.assertEqual(decision.estimate_basis, "historical_planning")
        self.assertIn("above the 4-944.60 TON quantity span", decision.warning)
        self.assertEqual(self.pricer.calls, [])

    def test_planning_range_api_payload_includes_total_band(self):
        self.slots["quantity"] = 2_000
        self.slots["letting_date"] = "2026-05"
        decision = self.orchestrator.decide(self.slots)

        payload = _build_response(
            SimpleNamespace(extractor=_UnexpectedNarrator()),
            "test-session",
            decision,
            "Price 2,000 tons",
        )

        estimate = payload["estimate"]
        self.assertEqual(estimate["estimate_basis"], "historical_planning")
        self.assertEqual(estimate["total_low"], 288_440.0)
        self.assertEqual(estimate["total_high"], 580_000.0)
        self.assertIn("planning range", payload["reply"])

    def test_missing_letting_date_blocks_prediction(self):
        decision = self.orchestrator.decide(self.slots)

        self.assertEqual(decision.action, "clarify")
        self.assertEqual(decision.followup_slot, "letting_date")
        self.assertEqual(self.pricer.calls, [])

    def test_letting_date_allows_prediction_without_material_index(self):
        self.slots["letting_date"] = "2026-05"

        decision = self.orchestrator.decide(self.slots)

        self.assertEqual(decision.action, "estimate")
        self.assertEqual(decision.estimate_basis, "model")
        self.assertEqual(len(self.pricer.calls), 1)
        self.assertEqual(self.pricer.calls[0]["letting_date"], "2026-05-01")
        self.assertNotIn("material_cost_index", self.pricer.calls[0])

    def test_prediction_carries_the_agency_item_code(self):
        self.slots["letting_date"] = "2026-05"

        self.orchestrator.decide(self.slots)

        self.assertEqual(self.pricer.calls[0]["agency_item_code"], "341-6069")

    def test_price_inside_the_historical_band_is_not_flagged(self):
        self.slots["letting_date"] = "2026-05"

        decision = self.orchestrator.decide(self.slots)

        self.assertIsNone(decision.warning)

    def test_price_far_outside_the_historical_band_is_flagged(self):
        self.slots["letting_date"] = "2026-05"
        self.pricer.predict = lambda payload: {
            "predicted_unit_price": 2_000.0,
            "low_estimate": 1_500.0,
            "high_estimate": 2_500.0,
        }

        decision = self.orchestrator.decide(self.slots)

        self.assertEqual(decision.action, "estimate")
        self.assertIsNotNone(decision.warning)
        self.assertIn("far above", decision.warning)

    def test_nearby_comparison_is_available_for_a_location_model_estimate(self):
        self.slots["letting_date"] = "2026-05"
        decision = self.orchestrator.decide(self.slots)

        self.assertTrue(self.orchestrator.can_compare_nearby(decision))

        payload = _build_response(
            SimpleNamespace(extractor=_UnexpectedNarrator()),
            "test-session",
            decision,
            "Price 100 tons",
            nearby_estimate_id="nearby-test-id",
        )
        self.assertEqual(payload["estimate"]["nearby_estimate_id"], "nearby-test-id")

    def test_nearby_comparison_only_returns_cheaper_predictions(self):
        self.slots["letting_date"] = "2026-05"
        decision = self.orchestrator.decide(self.slots)
        nearby_prices = {
            "San Antonio": 185.0,
            "Yoakum": 210.0,
            "Bryan": 175.0,
            "Waco": 200.0,
            "Brownwood": 190.0,
            "Houston": 220.0,
        }

        def predict(payload):
            price = nearby_prices[payload["district"]]
            return {
                "predicted_unit_price": price,
                "low_estimate": price - 20,
                "high_estimate": price + 30,
            }

        self.pricer.predict = predict
        result = self.orchestrator.cheaper_nearby_prices(decision)

        self.assertEqual(
            [row["location"] for row in result["alternatives"]],
            ["Bryan", "San Antonio", "Brownwood"],
        )
        self.assertEqual(result["alternatives"][0]["savings_per_unit"], 25.0)
        self.assertEqual(
            result["alternatives"][0]["total_savings_before_moving_costs"],
            2_500.0,
        )
        self.assertIn("Moving, delivery, mobilization", result["warning"])

    def test_historical_planning_estimate_has_no_nearby_button(self):
        self.slots["quantity"] = 2_000
        decision = self.orchestrator.decide(self.slots)

        self.assertFalse(self.orchestrator.can_compare_nearby(decision))


class NearbyLocationTests(unittest.TestCase):
    def test_locations_are_ranked_from_the_current_dot_area(self):
        self.assertEqual(
            nearby_locations("TX", "austin", limit=3),
            ["San Antonio", "Yoakum", "Bryan"],
        )

    def test_unknown_or_unsupported_location_has_no_candidates(self):
        self.assertEqual(nearby_locations("KS", "Wichita"), [])
        self.assertEqual(nearby_locations("TX", "Unknown"), [])


if __name__ == "__main__":
    unittest.main()
