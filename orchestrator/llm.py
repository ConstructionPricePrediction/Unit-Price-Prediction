from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

from orchestrator.model_runtime import extract_json, generate_batch, load_model
from orchestrator.units import normalize_state

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(
    os.environ.get(
        "LLM_MODEL_PATH",
        REPO_ROOT
        / "models"
        / "gemma-3n-E2B-it-GGUF"
        / "gemma-3n-E2B-it-Q8_0.gguf",
    )
)

SLOT_FIELDS = (
    "in_scope",
    "scope_reason",
    "item_description",
    "item_is_specific",
    "quantity",
    "unit",
    "state",
    "district",
    "region",
    "county",
    "letting_date",
)

EXTRACT_SYSTEM = """\
Extract fields from a state-DOT highway bid-item unit-price request. Supported \
states: Texas/TX/TxDOT, Kansas/KS/KDOT, Minnesota/MN/MnDOT, Oregon/OR/ODOT, and \
Washington/WA/WSDOT. Return only one JSON object. Always include the booleans \
"in_scope" and "item_is_specific". Include other keys only when they have a \
non-null value; never emit null keys.

Optional keys: "scope_reason", "item_description", "quantity", "unit", \
"state", "district", "region", "county", "letting_date".

Rules:
- Highway bid items are in scope, including paving, asphalt, concrete, drainage, \
guardrail, sidewalk/curb, earthwork, bridges, signs, signals, and pavement \
markings. A vague highway item remains in scope but item_is_specific=false. \
Out of scope: building trades, unsupported states, right-of-way/engineering/permit/\
design fees, whole-project costs, and non-highway-bid-item requests. Briefly set \
scope_reason only when out of scope.
- Copy item_description from the user's words. Set item_is_specific=false for \
broad terms such as asphalt, hot mix, or concrete. Never add specifications.
- Set quantity only when an amount is explicit. "Per ton/foot/each" is not a \
quantity of 1. Specification numbers such as Type 1 or 8-inch are not quantities. \
Do not convert units. Normalize the stated quantity unit to TON, SY, SF, CY, LF, \
FT, MI, EACH, HOUR, DAY, MO, AC, GAL, LB, STA, or LS.
- Normalize state to TX, KS, MN, OR, or WA. A clearly identifying city may imply \
state. District applies only to TX/MN; region only to OR/WA.
- Set letting_date as YYYY-MM only when both month and year are explicit. Never \
invent or default a value.\
"""

MERGE_SYSTEM = """\
You update a JSON object of extracted fields for a state DOT bid-item price \
question (states: TX, KS, MN, OR, WA). You are given the current fields, the \
clarifying question that was asked, and the user's answer. Merge the answer \
into the fields.

Respond with ONLY the full updated JSON object in exactly the same schema, \
changing only fields the answer provides. Use the same field rules as before: \
quantity is a number; unit is one of TON, SY, SF, CY, LF, FT, MI, EACH, HOUR, \
DAY, MO, AC, GAL, LB, STA, LS; state is one of TX/KS/MN/OR/WA; district is for \
TX/MN and region is for OR/WA; letting_date is YYYY-MM; unstated fields keep \
their current values. "Per ton/foot/each" is not a quantity of 1. Never infer \
a quantity or letting date. Only set letting_date when both month and year are \
explicitly stated.\
"""


def clean_slots(parsed: dict[str, Any] | None) -> dict[str, Any]:
    slots: dict[str, Any] = {field: None for field in SLOT_FIELDS}
    if not parsed:
        return slots
    slots["in_scope"] = bool(parsed.get("in_scope", False))
    specific = parsed.get("item_is_specific")
    slots["item_is_specific"] = bool(specific) if specific is not None else True
    for field in ("scope_reason", "item_description", "district", "region", "county"):
        value = parsed.get(field)
        if isinstance(value, str) and value.strip():
            slots[field] = value.strip()
    slots["state"] = normalize_state(parsed.get("state"))
    quantity = parsed.get("quantity")
    if (
        isinstance(quantity, (int, float))
        and not isinstance(quantity, bool)
        and quantity > 0
    ):
        slots["quantity"] = float(quantity)
    unit = parsed.get("unit")
    if isinstance(unit, str) and unit.strip():
        slots["unit"] = unit.strip().upper()
    date = parsed.get("letting_date")
    if isinstance(date, str):
        match = re.fullmatch(r"\s*(\d{4})-(0[1-9]|1[0-2])(?:-\d{2})?\s*", date)
        if match:
            slots["letting_date"] = f"{match.group(1)}-{match.group(2)}"
    return slots


_NUMBER_PATTERN = re.compile(r"(?<![\w.])(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?![\w.])")
_QUANTITY_WORD_PATTERN = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
    re.IGNORECASE,
)
_QUANTITY_WORD_VALUES = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
}
_QUANTITY_UNIT_PATTERN = re.compile(
    r"""
    \s*
    (?:
        tons?|tonnes?|
        cubic\s+(?:yards?|feet)|square\s+(?:yards?|feet)|linear\s+feet|
        cy|sy|sf|lf|ft|mi|miles?|
        each|ea|units?|days?|months?|mo|
        acres?|ac|gallons?|gal|pounds?|lbs?|lb|stations?|sta|ls
    )
    \b
    """,
    re.IGNORECASE | re.VERBOSE,
)
_MONTH_NUMBERS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def keep_only_explicit_values(
    slots: dict[str, Any],
    text: str,
    *,
    previous: dict[str, Any] | None = None,
    quantity_followup: bool = False,
) -> dict[str, Any]:
    result = dict(slots)
    previous = previous or {}

    quantity = result.get("quantity")
    previous_quantity = previous.get("quantity")
    if quantity is not None and quantity != previous_quantity:
        if not _has_explicit_quantity(
            text, float(quantity), allow_bare=quantity_followup
        ):
            result["quantity"] = previous_quantity

    letting_date = result.get("letting_date")
    previous_letting_date = previous.get("letting_date")
    if letting_date is not None and letting_date != previous_letting_date:
        if not _has_explicit_letting_date(text, str(letting_date)):
            result["letting_date"] = previous_letting_date

    return result


def _has_explicit_quantity(text: str, quantity: float, *, allow_bare: bool) -> bool:
    candidates: list[tuple[int, int]] = []
    for match in _NUMBER_PATTERN.finditer(text):
        try:
            value = float(match.group().replace(",", ""))
        except ValueError:
            continue
        if _numbers_close(value, quantity):
            candidates.append(match.span())
    for match in _QUANTITY_WORD_PATTERN.finditer(text):
        if _numbers_close(_QUANTITY_WORD_VALUES[match.group().lower()], quantity):
            candidates.append(match.span())

    for start, end in candidates:
        before = text[max(0, start - 24) : start]
        after = text[end : end + 32]
        if re.search(r"\bper\s*$", before, re.IGNORECASE):
            continue
        if allow_bare:
            return True
        if re.search(r"\b(?:quantity|qty)\s*(?:is|of|=|:)?\s*$", before, re.IGNORECASE):
            return True
        if re.search(r"(?:^|\s)[x×]\s*$", before, re.IGNORECASE):
            return True
        if re.match(r"\s*[x×](?:\s|$)", after, re.IGNORECASE):
            return True
        if _QUANTITY_UNIT_PATTERN.match(after):
            return True
    return False


def _has_explicit_letting_date(text: str, letting_date: str) -> bool:
    try:
        year_text, month_text = letting_date.split("-", maxsplit=1)
        year = int(year_text)
        month = int(month_text)
    except (TypeError, ValueError):
        return False

    if not re.search(rf"\b{year}\b", text):
        return False
    if any(
        _MONTH_NUMBERS[match.group().lower()] == month
        for match in _MONTH_PATTERN.finditer(text)
    ):
        return True

    numeric_date_patterns = (
        rf"\b{year}\s*[-/]\s*0?{month}(?:\s*[-/]\s*\d{{1,2}})?\b",
        rf"\b0?{month}\s*[-/]\s*{year}\b",
        rf"\b0?{month}\s*[-/]\s*\d{{1,2}}\s*[-/]\s*{year}\b",
    )
    return any(re.search(pattern, text) for pattern in numeric_date_patterns)


def _numbers_close(left: float, right: float) -> bool:
    return abs(left - right) <= max(1e-9, abs(right) * 1e-9)


class SlotExtractor:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        max_new_tokens: int = 96,
        *,
        device: str | None = None,
        quantize: bool | None = None,
    ) -> None:
        # Retain these keyword arguments temporarily for callers using the old API.
        del device, quantize
        self.tokenizer = None
        self.model = load_model(model_path)
        self.max_new_tokens = max_new_tokens

    def extract_batch(
        self, queries: list[str], batch_size: int = 4
    ) -> list[dict[str, Any]]:
        conversations = [
            [
                {"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": query},
            ]
            for query in queries
        ]
        extracted = self._run(
            conversations,
            batch_size,
            max_new_tokens=self.max_new_tokens,
        )
        return [
            keep_only_explicit_values(slots, query)
            for slots, query in zip(extracted, queries)
        ]

    def merge_batch(
        self,
        items: list[tuple[dict[str, Any], str, str]],
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        conversations = [
            [
                {"role": "system", "content": MERGE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        "Current fields:\n"
                        + json.dumps(slots, ensure_ascii=False)
                        + "\n\nQuestion asked: "
                        + question
                        + "\nUser answer: "
                        + answer
                    ),
                },
            ]
            for slots, question, answer in items
        ]
        merged = self._run(conversations, batch_size, max_new_tokens=192)

        for index, (previous, question, answer) in enumerate(items):
            for field in SLOT_FIELDS:
                if merged[index].get(field) is None and previous.get(field) is not None:
                    merged[index][field] = previous[field]
            merged[index] = keep_only_explicit_values(
                merged[index],
                answer,
                previous=previous,
                quantity_followup="quantity" in question.lower(),
            )
        return merged

    def extract(self, query: str) -> dict[str, Any]:
        return self.extract_batch([query], batch_size=1)[0]

    def merge(
        self, slots: dict[str, Any], question: str, answer: str
    ) -> dict[str, Any]:
        return self.merge_batch([(slots, question, answer)], batch_size=1)[0]

    def _run(
        self,
        conversations: list[list[dict]],
        batch_size: int,
        *,
        max_new_tokens: int,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for start in range(0, len(conversations), batch_size):
            batch = conversations[start : start + batch_size]
            replies = generate_batch(
                self.tokenizer,
                self.model,
                batch,
                max_new_tokens,
            )
            parsed = [extract_json(reply) for reply in replies]
            failed = [index for index, value in enumerate(parsed) if value is None]
            if failed:
                retry_replies = generate_batch(
                    self.tokenizer,
                    self.model,
                    [batch[index] for index in failed],
                    192,
                    json_output=True,
                )
                for index, reply in zip(failed, retry_replies):
                    parsed[index] = extract_json(reply)
            results.extend(clean_slots(value) for value in parsed)
        return results
