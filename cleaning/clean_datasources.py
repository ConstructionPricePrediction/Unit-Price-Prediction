from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


RAW_ROOT = Path("datasource")
OUTPUT_ROOT = Path("data/processed")

AGENCIES = ("KDOT", "MNDOT", "ORDOT", "TXDOT", "WSDOT")

CLEAN_COLUMNS = [
    "universal_id",
    "source_agency",
    "source_state",
    "source_dataset",
    "source_file",
    "source_sheet",
    "source_row_number",
    "source_period_month",
    "project_number",
    "contract_id",
    "job_number",
    "project_name",
    "project_description",
    "county",
    "district",
    "region",
    "letting_date",
    "advertisement_date",
    "bid_year",
    "bid_quarter",
    "agency_item_code",
    "item_description_raw",
    "item_description_clean",
    "quantity",
    "unit_raw",
    "unit_normalized",
    "price_kind",
    "bid_rank",
    "bidder_name",
    "is_low_bidder",
    "is_awarded",
    "unit_price",
    "extended_amount",
    "engineer_unit_price",
    "bidder_count",
    "usable_for_training",
    "quality_flags",
]


XLSX_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "pkgrel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean raw DOT bid data into one simplified bid-item-price CSV per source agency."
    )
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--agencies",
        nargs="+",
        default=list(AGENCIES),
        choices=AGENCIES,
        help="Agencies to clean. Defaults to all known datasources.",
    )
    return parser.parse_args()


def as_text(value: Any) -> Any:
    if value is None:
        return pd.NA
    if isinstance(value, float) and np.isnan(value):
        return pd.NA
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else pd.NA


def clean_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace(r"[\r\n\t]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )


def clean_description(series: pd.Series) -> pd.Series:
    return clean_text(series).str.upper()


def clean_code(series: pd.Series) -> pd.Series:
    return clean_text(series).str.replace(r"\.0$", "", regex=True)


def to_number(series: pd.Series) -> pd.Series:
    text = (
        series.astype("string")
        .str.strip()
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
    )
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.replace({"": pd.NA, "-": pd.NA, "nan": pd.NA})
    return pd.to_numeric(text, errors="coerce")


def to_integer(series: pd.Series) -> pd.Series:
    return to_number(series).round().astype("Int64")


def to_bool(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.upper()
    return text.isin({"1", "TRUE", "T", "YES", "Y"}).astype("boolean")


def excel_or_text_date(series: pd.Series) -> pd.Series:
    serial = to_number(series)
    text_values = series.astype("string").where(serial.isna())
    text_dates = pd.to_datetime(text_values, errors="coerce", format="mixed")
    serial_dates = pd.to_datetime("1899-12-30") + pd.to_timedelta(serial, unit="D")
    dates = text_dates.fillna(serial_dates)
    return dates.dt.date.astype("string").replace({"NaT": pd.NA})


def quarter_from_month(month: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(month, errors="coerce")
    quarter = ((numeric - 1) // 3 + 1).astype("Int64")
    return "Q" + quarter.astype("string")


def normalize_unit(series: pd.Series) -> pd.Series:
    raw = clean_text(series).str.upper()
    compact = raw.str.replace(r"[^A-Z0-9]", "", regex=True)
    mapping = {
        "LF": "FT",
        "LFT": "FT",
        "FOOT": "FT",
        "FEET": "FT",
        "FT": "FT",
        "SF": "SF",
        "SQFT": "SF",
        "SQUAREFOOT": "SF",
        "SQUAREFEET": "SF",
        "SY": "SY",
        "SQYD": "SY",
        "SQUAREYARD": "SY",
        "SQUAREYARDS": "SY",
        "CY": "CY",
        "CUYD": "CY",
        "CUBICYARD": "CY",
        "CUBICYARDS": "CY",
        "TON": "TON",
        "TONS": "TON",
        "EA": "EACH",
        "EACH": "EACH",
        "LS": "LS",
        "LUMPSUM": "LS",
        "HR": "HOUR",
        "HRS": "HOUR",
        "HOUR": "HOUR",
        "HOURS": "HOUR",
        "DAY": "DAY",
        "DAYS": "DAY",
        "AC": "ACRE",
        "ACRE": "ACRE",
        "ACRES": "ACRE",
        "MI": "MI",
        "MILE": "MI",
        "MILES": "MI",
        "GAL": "GAL",
        "GALLON": "GAL",
        "GALLONS": "GAL",
        "LB": "LB",
        "LBS": "LB",
    }
    return compact.map(mapping).fillna(raw)


def stable_hash(frame: pd.DataFrame, columns: list[str], prefix: str) -> pd.Series:
    if not columns:
        return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="string")

    existing = [column for column in columns if column in frame.columns]
    if not existing:
        return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="string")

    values = frame[existing].astype("string").fillna("")
    hashed = pd.util.hash_pandas_object(values, index=False)
    return (
        prefix + "_" + hashed.map(lambda value: f"{int(value):016x}").astype("string")
    )


def append_flag(flags: pd.Series, mask: pd.Series, flag: str) -> pd.Series:
    mask = mask.fillna(False).astype(bool)
    return flags.mask(mask & flags.ne(""), flags + ";" + flag).mask(
        mask & flags.eq(""), flag
    )


def add_quality_fields(frame: pd.DataFrame) -> pd.DataFrame:
    flags = pd.Series("", index=frame.index, dtype="string")

    invalid_quantity = frame["quantity"].isna() | frame["quantity"].le(0)
    invalid_price = frame["unit_price"].isna() | frame["unit_price"].le(0)
    unknown_unit = frame["unit_normalized"].isna()
    summary_like = (
        frame["item_description_clean"]
        .fillna("")
        .str.contains(r"\b(?:AVERAGE|AVG|TOTAL|SUBTOTAL|SUMMARY)\b", regex=True)
    )

    flags = append_flag(flags, invalid_quantity, "invalid_quantity")
    flags = append_flag(flags, invalid_price, "invalid_unit_price")
    flags = append_flag(flags, unknown_unit, "unknown_unit")
    flags = append_flag(flags, summary_like, "summary_like_row")

    usable = ~(invalid_quantity | invalid_price | unknown_unit | summary_like)
    frame["quality_flags"] = flags.replace({"": pd.NA})
    frame["usable_for_training"] = usable.astype("boolean")
    return frame


def finish_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    for column in CLEAN_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA

    text_columns = [
        "source_agency",
        "source_state",
        "source_dataset",
        "source_file",
        "source_sheet",
        "source_period_month",
        "project_number",
        "contract_id",
        "job_number",
        "project_name",
        "project_description",
        "county",
        "district",
        "region",
        "bid_quarter",
        "agency_item_code",
        "item_description_raw",
        "unit_raw",
        "unit_normalized",
        "price_kind",
        "bidder_name",
    ]
    for column in text_columns:
        frame[column] = clean_text(frame[column])

    frame["agency_item_code"] = clean_code(frame["agency_item_code"])
    frame["unit_normalized"] = normalize_unit(frame["unit_raw"])
    frame["item_description_clean"] = clean_description(frame["item_description_raw"])

    for column in [
        "source_row_number",
        "bid_year",
        "bid_rank",
        "bidder_count",
    ]:
        frame[column] = to_integer(frame[column])

    for column in [
        "quantity",
        "unit_price",
        "extended_amount",
        "engineer_unit_price",
    ]:
        frame[column] = to_number(frame[column])

    for column in ["is_low_bidder", "is_awarded"]:
        frame[column] = to_bool(frame[column])

    for column in ["letting_date", "advertisement_date"]:
        frame[column] = excel_or_text_date(frame[column])

    missing_extended = (
        frame["extended_amount"].isna()
        & frame["quantity"].notna()
        & frame["unit_price"].notna()
    )
    frame.loc[missing_extended, "extended_amount"] = (
        frame.loc[missing_extended, "quantity"]
        * frame.loc[missing_extended, "unit_price"]
    )

    frame["universal_id"] = stable_hash(
        frame,
        [
            "source_agency",
            "source_file",
            "source_sheet",
            "source_row_number",
            "agency_item_code",
            "price_kind",
            "bid_rank",
        ],
        "obs",
    )

    frame = add_quality_fields(frame)
    return frame[CLEAN_COLUMNS]


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    read_options = {
        "dtype": "string",
        "keep_default_na": False,
        "low_memory": False,
        **kwargs,
    }
    for encoding in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding, **read_options)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding_errors="replace", **read_options)


def clean_kdot(raw_root: Path) -> Iterator[pd.DataFrame]:
    paths = sorted((raw_root / "KDOT").glob("*/*.CSV"))
    for path in paths:
        raw = read_csv(path)
        month_token = path.stem
        bid_year = int("20" + month_token[:2])
        bid_month = int(month_token[2:])

        frame = pd.DataFrame(index=raw.index)
        frame["source_agency"] = "KDOT"
        frame["source_state"] = "KS"
        frame["source_dataset"] = "kdot_monthly_bid_tabs"
        frame["source_file"] = str(path)
        frame["source_row_number"] = raw.index + 2
        frame["source_period_month"] = f"{bid_year:04d}-{bid_month:02d}"
        frame["bid_year"] = bid_year
        frame["bid_quarter"] = quarter_from_month(
            pd.Series([bid_month] * len(raw), index=raw.index)
        )
        frame["contract_id"] = raw["PROPOSAL_NM"]
        frame["project_number"] = raw["PROJECT_NM"]
        frame["county"] = raw["DESCR"]
        frame["agency_item_code"] = raw["REFITEM_NM"]
        frame["item_description_raw"] = raw["DESCR_1"]
        frame["unit_raw"] = raw["UNIT"]
        frame["quantity"] = raw["QTY"]
        frame["unit_price"] = raw["BIDPRICE"]
        frame["extended_amount"] = raw["EXTENDEDAMOUNT"]
        frame["bidder_name"] = raw["VENDORNAME"]
        frame["price_kind"] = "vendor_bid"

        group_cols = ["PROPOSAL_NM", "REFITEM_NM", "QTY"]
        frame["bidder_count"] = raw.groupby(group_cols)["VENDORNAME"].transform(
            "nunique"
        )
        yield frame


def clean_txdot(raw_root: Path, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
    path = raw_root / "TXDOT" / "TxDoT.csv"
    for chunk_number, raw in enumerate(read_csv(path, chunksize=chunksize)):
        start = chunk_number * chunksize
        low_bidder = to_bool(raw["LOW BIDDER FLAG"])

        frame = pd.DataFrame(index=raw.index)
        frame["source_agency"] = "TXDOT"
        frame["source_state"] = "TX"
        frame["source_dataset"] = "txdot_bid_items"
        frame["source_file"] = str(path)
        frame["source_row_number"] = start + np.arange(len(raw)) + 2
        frame["letting_date"] = raw["PROJECT ACTUAL LET DATE"]
        frame["project_number"] = raw["PROJECT NUMBER"]
        frame["project_name"] = raw["PROJECT NAME"]
        frame["project_description"] = raw["SHORT DESCRIPTION"]
        frame["county"] = raw["COUNTY"]
        frame["district"] = raw["DISTRICT/ DIVISION"]
        frame["agency_item_code"] = raw["BID CODE"]
        frame["item_description_raw"] = raw["BID ITEM DESCRIPTION"]
        frame["quantity"] = raw["BID ITEM QUANTITY"]
        frame["unit_raw"] = raw["MEASUREMENT UNIT"]
        frame["unit_price"] = raw["BID ITEM UNIT PRICE AMOUNT"]
        frame["bid_rank"] = raw["BID RANK SEQUENCE NUMBER"]
        frame["bidder_name"] = raw["VENDOR NAME"]
        frame["is_low_bidder"] = low_bidder
        frame["is_awarded"] = low_bidder
        frame["price_kind"] = np.where(
            low_bidder.fillna(False).to_numpy(dtype=bool), "awarded_bid", "vendor_bid"
        )
        frame["engineer_unit_price"] = raw["ENGINEER'S ESTIMATE UNIT PRICE"]
        yield frame


def _column_index(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref).group(0)
    index = 0
    for char in letters:
        index = index * 26 + ord(char) - 64
    return index - 1


def _shared_strings(workbook: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in workbook.namelist():
        return []

    root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
    strings = []
    for item in root.findall("main:si", XLSX_NS):
        text = "".join(node.text or "" for node in item.iter(f"{{{XLSX_NS['main']}}}t"))
        strings.append(text)
    return strings


def _sheet_path(workbook: zipfile.ZipFile, sheet_name: str) -> str:
    workbook_root = ET.fromstring(workbook.read("xl/workbook.xml"))
    relationships = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
    relationship_targets = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in relationships.findall("pkgrel:Relationship", XLSX_NS)
    }

    for sheet in workbook_root.find("main:sheets", XLSX_NS).findall(
        "main:sheet", XLSX_NS
    ):
        if sheet.attrib["name"] == sheet_name:
            relationship_id = sheet.attrib[f"{{{XLSX_NS['rel']}}}id"]
            target = relationship_targets[relationship_id]
            if target.startswith("/xl/"):
                return target.lstrip("/")
            if target.startswith("worksheets/"):
                return "xl/" + target
            return "xl/worksheets/" + target.rsplit("/", 1)[-1]

    raise ValueError(f"Sheet {sheet_name!r} was not found")


def _iter_xlsx_rows(path: Path, sheet_name: str) -> Iterator[tuple[int, list[Any]]]:
    with zipfile.ZipFile(path) as workbook:
        shared_strings = _shared_strings(workbook)
        sheet_root = ET.fromstring(workbook.read(_sheet_path(workbook, sheet_name)))

        for row in sheet_root.findall("main:sheetData/main:row", XLSX_NS):
            values: list[Any] = []
            last_index = -1
            for cell in row.findall("main:c", XLSX_NS):
                column_index = _column_index(cell.attrib["r"])
                while last_index + 1 < column_index:
                    values.append(pd.NA)
                    last_index += 1

                cell_type = cell.attrib.get("t")
                raw_value = cell.find("main:v", XLSX_NS)
                value: Any = pd.NA if raw_value is None else raw_value.text
                if cell_type == "s" and value is not pd.NA:
                    value = shared_strings[int(value)]
                elif cell_type == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.iter(f"{{{XLSX_NS['main']}}}t")
                    )
                values.append(value)
                last_index = column_index

            yield int(row.attrib.get("r", "0")), values


def _unique_headers(values: list[Any]) -> list[str]:
    headers: list[str] = []
    seen: dict[str, int] = {}
    for index, value in enumerate(values):
        header = as_text(value)
        if pd.isna(header):
            header = f"unnamed_{index}"
        header = str(header)
        seen[header] = seen.get(header, 0) + 1
        if seen[header] > 1:
            header = f"{header}_{seen[header]}"
        headers.append(header)
    return headers


def read_xlsx_sheet(
    path: Path,
    sheet_name: str,
    header_contains: str,
) -> pd.DataFrame:
    rows = list(_iter_xlsx_rows(path, sheet_name))
    header_position: int | None = None
    headers: list[str] | None = None
    for position, (_, values) in enumerate(rows):
        cleaned_values = [as_text(value) for value in values]
        if header_contains in {
            str(value) for value in cleaned_values if not pd.isna(value)
        }:
            header_position = position
            headers = _unique_headers(cleaned_values)
            break

    if header_position is None or headers is None:
        raise ValueError(
            f"Could not find header containing {header_contains!r} in {path}"
        )

    records: list[list[Any]] = []
    source_rows: list[int] = []
    for source_row, values in rows[header_position + 1 :]:
        if not any(not pd.isna(as_text(value)) for value in values):
            continue
        padded = values[: len(headers)] + [pd.NA] * max(0, len(headers) - len(values))
        records.append(padded[: len(headers)])
        source_rows.append(source_row)

    frame = pd.DataFrame(records, columns=headers)
    frame["_source_row_number"] = source_rows
    return frame


def clean_mndot(raw_root: Path) -> Iterator[pd.DataFrame]:
    path = raw_root / "MNDOT" / "mnDOT.xlsx"
    raw = read_xlsx_sheet(path, "Export Worksheet", "Item Number")

    base = pd.DataFrame(index=raw.index)
    base["source_agency"] = "MNDOT"
    base["source_state"] = "MN"
    base["source_dataset"] = "mndot_bid_tabs"
    base["source_file"] = str(path)
    base["source_sheet"] = "Export Worksheet"
    base["source_row_number"] = raw["_source_row_number"]
    base["letting_date"] = raw["Letting Date"]
    base["bid_quarter"] = raw["Quarter"]
    base["contract_id"] = raw["Contract ID"]
    base["project_number"] = raw["Sp Number"]
    base["project_description"] = raw["Proposal Section"]
    base["county"] = raw["County"]
    base["district"] = raw["District"]
    base["agency_item_code"] = raw["Item Number"]
    base["item_description_raw"] = raw["Item Description"]
    base["unit_raw"] = raw["Units"]
    base["quantity"] = raw["Quantity"]
    base["engineer_unit_price"] = raw["Engineers Est"]

    prices = [
        ("Awarded Price", "awarded_bid", 1, True),
        ("Second Bidder", "second_bid", 2, False),
        ("Third Bidder", "third_bid", 3, False),
        ("Fourth Bidder", "fourth_bid", 4, False),
    ]

    bidder_count = (
        raw[[column for column, *_ in prices]].replace("", pd.NA).notna().sum(axis=1)
    )
    frames = []
    for column, price_kind, rank, is_awarded in prices:
        part = base.copy()
        part["unit_price"] = raw[column]
        part["price_kind"] = price_kind
        part["bid_rank"] = rank
        part["is_awarded"] = is_awarded
        part["is_low_bidder"] = is_awarded
        part["bidder_count"] = bidder_count
        part = part[to_number(part["unit_price"]).notna()]
        frames.append(part)

    yield pd.concat(frames, ignore_index=True)


def clean_ordot(raw_root: Path) -> Iterator[pd.DataFrame]:
    paths = sorted((raw_root / "ORDOT").glob("*.xlsx"))

    for path in paths:
        raw = read_xlsx_sheet(path, "BID DATA", "BID DATE")

        frame = pd.DataFrame(index=raw.index)
        frame["source_agency"] = "ORDOT"
        frame["source_state"] = "OR"
        frame["source_dataset"] = "ordot_bid_data_program"
        frame["source_file"] = str(path)
        frame["source_sheet"] = "BID DATA"
        frame["source_row_number"] = raw["_source_row_number"]
        frame["letting_date"] = raw["BID DATE"]
        frame["bid_year"] = raw["YEAR"]
        frame["bid_quarter"] = raw["QUARTER"]
        frame["contract_id"] = raw["CONTRACT NO."]
        frame["region"] = raw["REGION"]
        frame["project_name"] = raw["PROJECT NAME"]
        frame["agency_item_code"] = raw["ITEM NO."]
        frame["item_description_raw"] = raw["ITEM DESCRIPTION"]
        frame["unit_raw"] = raw["UNITS"]
        frame["quantity"] = raw["QUANTITY"]
        frame["unit_price"] = raw["CALCULATED UNIT PRICE"]
        frame["extended_amount"] = raw["EXTENDED AMT."]
        frame["bid_rank"] = raw["VENDOR RANKING"]
        numeric_rank = to_integer(frame["bid_rank"])
        is_low = numeric_rank.eq(1).fillna(False)
        frame["price_kind"] = np.where(
            is_low.to_numpy(dtype=bool), "low_bid", "vendor_bid"
        )
        frame["is_low_bidder"] = is_low
        frame["is_awarded"] = is_low
        frame["bidder_count"] = numeric_rank.groupby(
            [frame["contract_id"], frame["agency_item_code"], frame["quantity"]]
        ).transform("max")

        yield frame


def clean_wsdot(raw_root: Path) -> Iterator[pd.DataFrame]:
    path = raw_root / "WSDOT" / "WSDOT2020-2026.xlsx"
    raw = read_xlsx_sheet(path, "Sheet1", "Standard Item Number")

    region = clean_text(raw["Standard Item Number"]).where(
        raw["Unit Of Measure"].isna() & raw["Item Description"].isna()
    )
    region = region.ffill()

    item_rows = raw["Job Number"].notna() & raw["Standard Item Number"].notna()
    raw = raw[item_rows].copy()
    region = region[item_rows]

    base = pd.DataFrame(index=raw.index)
    base["source_agency"] = "WSDOT"
    base["source_state"] = "WA"
    base["source_dataset"] = "wsdot_unit_price_tabulation"
    base["source_file"] = str(path)
    base["source_sheet"] = "Sheet1"
    base["source_row_number"] = raw["_source_row_number"]
    base["region"] = region
    base["agency_item_code"] = raw["Standard Item Number"]
    base["unit_raw"] = raw["Unit Of Measure"]
    base["item_description_raw"] = raw["Item Description"]
    base["job_number"] = raw["Job Number"]
    base["contract_id"] = raw["Contract Number"]
    base["advertisement_date"] = raw["AD Date"]
    base["quantity"] = raw["Planned Quantity"]

    prices = [
        ("Low Bid", "low_bid", 1),
        ("Second Bid", "second_bid", 2),
        ("Third Bid", "third_bid", 3),
    ]
    bidder_count = (
        raw[[column for column, *_ in prices]].apply(to_number).gt(0).sum(axis=1)
    )
    frames = []
    for column, price_kind, rank in prices:
        part = base.copy()
        part["unit_price"] = raw[column]
        part["price_kind"] = price_kind
        part["bid_rank"] = rank
        part["is_low_bidder"] = rank == 1
        part["is_awarded"] = rank == 1
        part["bidder_count"] = bidder_count
        part = part[to_number(part["unit_price"]).gt(0)]
        frames.append(part)

    yield pd.concat(frames, ignore_index=True)


CLEANERS = {
    "KDOT": clean_kdot,
    "MNDOT": clean_mndot,
    "ORDOT": clean_ordot,
    "TXDOT": clean_txdot,
    "WSDOT": clean_wsdot,
}


def write_agency(agency: str, raw_root: Path, output_root: Path) -> tuple[Path, int]:
    output_dir = output_root / agency
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{agency.lower()}_cleaned.csv"
    if output_path.exists():
        output_path.unlink()

    total_rows = 0
    first_chunk = True
    for chunk in CLEANERS[agency](raw_root):
        cleaned = finish_frame(chunk)
        cleaned.to_csv(
            output_path,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk,
        )
        total_rows += len(cleaned)
        first_chunk = False

    return output_path, total_rows


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    summary = []
    for agency in args.agencies:
        output_path, row_count = write_agency(agency, args.raw_root, args.output_root)
        summary.append(
            {"agency": agency, "rows": row_count, "output": str(output_path)}
        )
        print(f"{agency}: wrote {row_count:,} rows to {output_path}", flush=True)

    summary_path = args.output_root / "cleaning_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Manifest: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
