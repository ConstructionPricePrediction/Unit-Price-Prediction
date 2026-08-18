from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = Path(
    os.environ.get("PROCESSED_DATA_DIR", REPO_ROOT / "data" / "processed")
)


INDEX_CACHE_PATH = Path(
    os.environ.get(
        "ITEM_UNIT_INDEX_PATH",
        REPO_ROOT / "orchestrator" / "artifacts" / "item_unit_index_v4.csv",
    )
)
TRAIN_CUTOFF = "2025-10-22"


@dataclass(frozen=True)
class ItemStats:
    count: int
    price_p25: float
    price_p50: float
    price_p75: float
    qty_min: float
    qty_max: float

    agency_item_code: str | None = None


@dataclass(frozen=True)
class StateInfo:
    code: str
    agency: str
    name: str
    loc_field: str | None
    loc_label: str | None
    locations: tuple[str, ...]


STATES: dict[str, StateInfo] = {
    "TX": StateInfo(
        "TX",
        "TXDOT",
        "Texas",
        "district",
        "district",
        (
            "Abilene",
            "Amarillo",
            "Atlanta",
            "Austin",
            "Beaumont",
            "Brownwood",
            "Bryan",
            "Childress",
            "Corpus Christi",
            "Dallas",
            "El Paso",
            "Fort Worth",
            "Houston",
            "Laredo",
            "Lubbock",
            "Lufkin",
            "Odessa",
            "Paris",
            "Pharr",
            "San Angelo",
            "San Antonio",
            "Tyler",
            "Waco",
            "Wichita Falls",
            "Yoakum",
        ),
    ),
    "KS": StateInfo("KS", "KDOT", "Kansas", None, None, ()),
    "MN": StateInfo(
        "MN",
        "MNDOT",
        "Minnesota",
        "district",
        "district",
        (
            "1",
            "2",
            "3",
            "4",
            "6",
            "7",
            "8",
            "M",
        ),
    ),
    "OR": StateInfo(
        "OR",
        "ORDOT",
        "Oregon",
        "region",
        "region",
        (
            "1",
            "2",
            "3",
            "4",
            "5",
        ),
    ),
    "WA": StateInfo(
        "WA",
        "WSDOT",
        "Washington",
        "region",
        "region",
        (
            "Eastern",
            "Marine",
            "North Central",
            "Northwest",
            "Olympia SVC Center",
            "Olympic",
            "South Central",
            "Southwest",
        ),
    ),
}


STATE_ALIASES = {
    "TX": "TX",
    "TEXAS": "TX",
    "TXDOT": "TX",
    "TEX": "TX",
    "KS": "KS",
    "KANSAS": "KS",
    "KDOT": "KS",
    "MN": "MN",
    "MINNESOTA": "MN",
    "MNDOT": "MN",
    "MINN": "MN",
    "OR": "OR",
    "OREGON": "OR",
    "ORDOT": "OR",
    "ODOT": "OR",
    "WA": "WA",
    "WASHINGTON": "WA",
    "WSDOT": "WA",
    "WASH": "WA",
}

AGENCY_TO_STATE = {info.agency: code for code, info in STATES.items()}


def normalize_state(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    key = raw.strip().upper()
    if key in STATE_ALIASES:
        return STATE_ALIASES[key]
    if key in STATES:
        return key
    return None


def state_info(code: str | None) -> StateInfo | None:
    return STATES.get(code) if code else None


UNIT_ALIASES = {
    "TON": "TON",
    "TONS": "TON",
    "TN": "TON",
    "LF": "FT",
    "FT": "FT",
    "FOOT": "FT",
    "FEET": "FT",
    "LIN FT": "FT",
    "LNFT": "FT",
    "MI": "MI",
    "MILE": "MI",
    "MILES": "MI",
    "SY": "SY",
    "SQ YD": "SY",
    "SQYD": "SY",
    "SQUARE YARD": "SY",
    "SQUARE YARDS": "SY",
    "SF": "SF",
    "SQ FT": "SF",
    "SQFT": "SF",
    "SQUARE FOOT": "SF",
    "SQUARE FEET": "SF",
    "CY": "CY",
    "CU YD": "CY",
    "CUYD": "CY",
    "CUBIC YARD": "CY",
    "CUBIC YARDS": "CY",
    "CF": "CF",
    "CU FT": "CF",
    "CUBIC FOOT": "CF",
    "CUBIC FEET": "CF",
    "EACH": "EACH",
    "EA": "EACH",
    "HOUR": "HOUR",
    "HR": "HOUR",
    "HOURS": "HOUR",
    "HRS": "HOUR",
    "DAY": "DAY",
    "DAYS": "DAY",
    "MO": "MO",
    "MONTH": "MO",
    "MONTHS": "MO",
    "AC": "AC",
    "ACRE": "AC",
    "ACRES": "AC",
    "GAL": "GAL",
    "GALLON": "GAL",
    "GALLONS": "GAL",
    "LB": "LB",
    "LBS": "LB",
    "POUND": "LB",
    "POUNDS": "LB",
    "LS": "LS",
    "LUMP SUM": "LS",
    "LSUM": "LS",
    "STA": "STA",
    "STATION": "STA",
    "STATIONS": "STA",
    "YD": "YD",
    "YARD": "YD",
    "YARDS": "YD",
    "IN": "IN",
    "INCH": "IN",
    "INCHES": "IN",
}


EXACT_CONVERSIONS = {
    ("MI", "FT"): 5280.0,
    ("FT", "MI"): 1.0 / 5280.0,
    ("MI", "STA"): 52.8,
    ("STA", "FT"): 100.0,
    ("FT", "STA"): 0.01,
    ("YD", "FT"): 3.0,
    ("FT", "YD"): 1.0 / 3.0,
    ("IN", "FT"): 1.0 / 12.0,
    ("FT", "IN"): 12.0,
    ("SF", "SY"): 1.0 / 9.0,
    ("SY", "SF"): 9.0,
    ("AC", "SY"): 4840.0,
    ("SY", "AC"): 1.0 / 4840.0,
    ("AC", "SF"): 43560.0,
    ("SF", "AC"): 1.0 / 43560.0,
    ("CF", "CY"): 1.0 / 27.0,
    ("CY", "CF"): 27.0,
}


@dataclass(frozen=True)
class AssumptionConversion:
    factor: float
    assumption: str
    question: str


ASSUMPTION_CONVERSIONS = {
    ("DAY", "HOUR"): AssumptionConversion(
        factor=10.0,
        assumption="assumed 10 work hours per day",
        question="How many work hours per day should I assume to convert days to bid hours?",
    ),
    ("HOUR", "DAY"): AssumptionConversion(
        factor=0.1,
        assumption="assumed 10 work hours per day",
        question="How many work hours per day should I assume to convert hours to bid days?",
    ),
    ("MO", "DAY"): AssumptionConversion(
        factor=30.0,
        assumption="assumed 30 calendar days per month",
        question="How many working days per month should I assume?",
    ),
}


ABBREVIATION_EXPANSIONS = [
    (r"\bD GR\b|\bDGR\b", "DENSE GRADED"),
    (r"\bHMA\b", "HOT MIX ASPHALT"),
    (r"\bTY\b", "TYPE"),
    (r"\bMTL\b", "METAL"),
    (r"\bGD FEN\b", "GUARDRAIL"),
    (r"\bGUARD FENCE\b", "GUARDRAIL"),
    (r"\bTIM\b", "TIMBER"),
    (r"\bRC\b", "REINFORCED CONCRETE"),
    (r"\bCONC\b", "CONCRETE"),
    (r"\bCL\b", "CLASS"),
    (r"\bREMOV\b", "REMOVING"),
    (r"\bEXCAV\b", "EXCAVATION"),
    (r"\bEMBANK\b", "EMBANKMENT"),
    (r"\bSTRUCT\b", "STRUCTURE"),
    (r"\bMTRX\b", "MATRIX"),
    (r"\bASPH\b", "ASPHALT"),
    (r"\bPVMT\b", "PAVEMENT"),
    (r"\bMRKG\b|\bMRK\b", "MARKING"),
    (r"\bGALV\b", "GALVANIZED"),
    (r"\bALUM\b", "ALUMINUM"),
    (r"\bILLUM\b", "ILLUMINATION"),
    (r"\bSGL\b", "SINGLE"),
    (r"\bDBL\b", "DOUBLE"),
    (r"\bMISC\b", "MISCELLANEOUS"),
    (r"\bTMA\b", "TRUCK MOUNTED ATTENUATOR"),
    (r"\bCEM\b", "CEMENT"),
    (r"\bFLEX\b", "FLEXIBLE"),
    (r"\bTRT\b", "TREATED"),
    (r"\bDRIVEWAYS?\b", "DRIVEWAY"),
    (r"(?<=\d )IN\b|\bIN\b(?= \d)", "INCH"),
    (r"\bLINEAR FEET\b|\bLINEAR FOOT\b", "FT"),
]


def _dominant_value(values: pd.Series) -> str | None:
    counts = values.dropna().value_counts()
    return str(counts.index[0]) if len(counts) else None


def canonicalize_item_text(text: str) -> str:
    text = (text or "").upper()
    text = text.replace("&", " AND ")
    text = re.sub(r"[-_/(),.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for pattern, replacement in ABBREVIATION_EXPANSIONS:
        text = re.sub(pattern, replacement, text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_unit(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    return UNIT_ALIASES.get(raw.strip().upper().rstrip("."), raw.strip().upper())


@dataclass(frozen=True)
class UnitResolution:
    status: str
    quantity: float | None = None
    unit: str | None = None
    assumption: str | None = None
    question: str | None = None


def resolve_unit(
    stated_quantity: float,
    stated_unit: str | None,
    bid_unit: str | None,
) -> UnitResolution:
    stated_unit = normalize_unit(stated_unit)
    bid_unit = normalize_unit(bid_unit)

    if bid_unit is None or stated_unit == bid_unit:
        return UnitResolution("ok", stated_quantity, stated_unit or bid_unit)
    if stated_unit is None:
        return UnitResolution(
            "ask",
            question=f"What unit is the quantity in? This item is typically bid per {bid_unit}.",
        )

    exact = EXACT_CONVERSIONS.get((stated_unit, bid_unit))
    if exact is not None:
        converted = stated_quantity * exact
        return UnitResolution(
            "converted",
            converted,
            bid_unit,
            assumption=(
                f"converted {stated_quantity:g} {stated_unit} to {converted:g} {bid_unit} "
                f"(exact conversion)"
            ),
        )

    assumed = ASSUMPTION_CONVERSIONS.get((stated_unit, bid_unit))
    if assumed is not None:
        return UnitResolution("assumption", question=assumed.question)

    return UnitResolution(
        "ask",
        question=(
            f"This item is bid per {bid_unit}, but the quantity is stated in {stated_unit} "
            f"and there is no direct conversion. What is the quantity in {bid_unit}?"
        ),
    )


class ItemUnitIndex:
    def __init__(self, stats: pd.DataFrame) -> None:
        self.stats = stats
        self._stats_by_agency = {
            str(agency): group.copy()
            for agency, group in stats.groupby("source_agency", observed=False)
        }
        self._agencies: dict[str, _AgencyIndex] = {}

    def agencies(self) -> list[str]:
        return list(self._stats_by_agency)

    def _index_for(self, agency: str) -> _AgencyIndex | None:
        if agency in self._agencies:
            return self._agencies[agency]
        stats = self._stats_by_agency.get(agency)
        if stats is None:
            return None
        index = _AgencyIndex(agency, stats)
        self._agencies[agency] = index
        return index

    def match(self, description: str, agency: str) -> tuple[str | None, float]:
        index = self._index_for(agency)
        return index.match(description) if index else (None, 0.0)

    def unit_shares(
        self, matched_description: str, agency: str
    ) -> list[tuple[str, float]]:
        index = self._index_for(agency)
        return index.unit_shares(matched_description) if index else []

    def candidates(self, description: str, agency: str, n: int = 3) -> list[str]:
        index = self._index_for(agency)
        return index.candidates(description, n) if index else []

    def stats_for(
        self, matched_description: str, agency: str, unit: str
    ) -> ItemStats | None:
        index = self._index_for(agency)
        return index.stats_for(matched_description, unit) if index else None

    @classmethod
    def load_or_build(
        cls,
        cache_path: Path = INDEX_CACHE_PATH,
        data_dir: Path = PROCESSED_DATA_DIR,
        train_cutoff: str = TRAIN_CUTOFF,
    ) -> "ItemUnitIndex":
        if cache_path.exists():
            return cls(
                pd.read_csv(
                    cache_path,
                    dtype={
                        "source_agency": "string",
                        "item_description_clean": "string",
                        "unit_normalized": "string",
                        "agency_item_code": "string",
                    },
                )
            )
        stats = cls._build_stats(data_dir, train_cutoff)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        stats.to_csv(cache_path, index=False)
        return cls(stats)

    @staticmethod
    def _build_stats(data_dir: Path, train_cutoff: str) -> pd.DataFrame:
        usecols = [
            "source_agency",
            "item_description_clean",
            "unit_normalized",
            "agency_item_code",
            "unit_price",
            "quantity",
            "letting_date",
            "usable_for_training",
        ]
        frames = []
        for path in sorted(data_dir.glob("*/*_cleaned.csv")):
            frame = pd.read_csv(path, usecols=usecols, low_memory=False)
            frames.append(frame)
        if not frames:
            raise FileNotFoundError(f"No cleaned CSVs under {data_dir}/*/")
        data = pd.concat(frames, ignore_index=True)

        usable = (
            data["usable_for_training"]
            .astype("string")
            .str.lower()
            .isin({"true", "1", "yes", "y"})
        )
        dated = pd.to_datetime(data["letting_date"], errors="coerce")
        after_cutoff = dated.notna() & (dated >= pd.Timestamp(train_cutoff))
        data = data[usable & ~after_cutoff].copy()

        data["source_agency"] = (
            data["source_agency"].astype("string").str.upper().str.strip()
        )
        data["item_description_clean"] = (
            data["item_description_clean"].astype("string").str.upper().str.strip()
        )
        data["unit_normalized"] = (
            data["unit_normalized"].astype("string").str.upper().str.strip()
        )
        data["agency_item_code"] = (
            data["agency_item_code"].astype("string").str.upper().str.strip()
        )
        data["unit_price"] = pd.to_numeric(data["unit_price"], errors="coerce")
        data["quantity"] = pd.to_numeric(data["quantity"], errors="coerce")
        data = data[
            data["source_agency"].notna()
            & data["item_description_clean"].notna()
            & data["unit_normalized"].notna()
            & (data["unit_price"] > 0)
        ]

        keys = ["source_agency", "item_description_clean", "unit_normalized"]
        grp = data.groupby(keys, observed=False)
        price = grp["unit_price"]
        qty = grp["quantity"]
        stats = pd.DataFrame(
            {
                "count": price.size(),
                "price_p25": price.quantile(0.25),
                "price_p50": price.quantile(0.50),
                "price_p75": price.quantile(0.75),
                "qty_min": qty.min(),
                "qty_max": qty.max(),
                "agency_item_code": grp["agency_item_code"].agg(_dominant_value),
            }
        ).reset_index()
        return stats.sort_values("count", ascending=False).reset_index(drop=True)


class _AgencyIndex:
    def __init__(self, agency: str, stats: pd.DataFrame) -> None:
        self.agency = agency
        self._by_desc = {
            desc: group.sort_values("count", ascending=False)
            for desc, group in stats.groupby("item_description_clean", observed=False)
        }

        self._counts = {
            desc: int(group["count"].sum()) for desc, group in self._by_desc.items()
        }
        self._descriptions = list(self._by_desc.keys())
        self._canonical = [canonicalize_item_text(desc) for desc in self._descriptions]
        self._fit_fuzzy()

    def _fit_fuzzy(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.neighbors import NearestNeighbors

        self._vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**18,
            alternate_sign=False,
            dtype=np.float32,
        )
        self._matrix = self._vectorizer.transform(self._canonical)
        self._neighbors = NearestNeighbors(
            n_neighbors=1, metric="cosine", algorithm="brute"
        ).fit(self._matrix)

    def match(self, description: str) -> tuple[str | None, float]:
        text = (description or "").strip().upper()
        if not text:
            return None, 0.0
        if text in self._by_desc:
            return text, 1.0
        query = self._vectorizer.transform([canonicalize_item_text(text)])
        distances, indices = self._neighbors.kneighbors(query)
        similarity = max(1.0 - float(distances[0][0]), 0.0)
        return self._descriptions[int(indices[0][0])], similarity

    def unit_shares(self, matched_description: str) -> list[tuple[str, float]]:
        group = self._by_desc.get(matched_description)
        if group is None:
            return []
        total = float(group["count"].sum())
        return [(row.unit_normalized, row.count / total) for row in group.itertuples()]

    def stats_for(self, matched_description: str, unit: str) -> ItemStats | None:
        group = self._by_desc.get(matched_description)
        if group is None:
            return None
        rows = group[group["unit_normalized"] == unit]
        if rows.empty:
            rows = group
        row = rows.iloc[0]
        code = row.get("agency_item_code")
        return ItemStats(
            count=int(row["count"]),
            price_p25=float(row["price_p25"]),
            price_p50=float(row["price_p50"]),
            price_p75=float(row["price_p75"]),
            qty_min=float(row["qty_min"]),
            qty_max=float(row["qty_max"]),
            agency_item_code=str(code) if pd.notna(code) else None,
        )

    def candidates(self, description: str, n: int = 3) -> list[str]:
        canon = canonicalize_item_text(description or "")
        tokens = {tok for tok in canon.split() if len(tok) >= 3}
        if not tokens:
            return []
        query_vec = self._vectorizer.transform([canon])
        sims = (self._matrix @ query_vec.T).toarray().ravel()
        scored = []
        for i, (desc, canonical) in enumerate(zip(self._descriptions, self._canonical)):
            if tokens & set(canonical.split()):
                scored.append((float(sims[i]), self._counts.get(desc, 0), desc))
        scored.sort(reverse=True)
        return [desc for _, _, desc in scored[:n]]
