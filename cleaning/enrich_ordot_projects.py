from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


INDEX_PATH = Path("data/processed/project_identifier_index.csv")
CLEANED_PATH = Path("data/processed/ORDOT/ordot_cleaned.csv")
OUTPUT_PATH = Path("data/processed/ORDOT/ordot_index_project_descriptions.csv")

SHAREPOINT_WEB = "https://www.oregon.gov/odot/Business/Procurement"
PROJECT_LIST_API = (
    SHAREPOINT_WEB
    + "/_api/web/GetList('/ODOT/Business/Procurement/Lists/Project')/items?$top=5000"
)
ACPA_PBR_LIST_API = (
    SHAREPOINT_WEB
    + "/_api/web/GetList('/ODOT/Business/Procurement/Lists/ACPA%20%20PBR')/items?$top=5000"
)
BID_AWARD_URL = "https://www.oregon.gov/odot/Business/Procurement/Pages/Bid_Award.aspx"
ARCHIVE_URL = "https://www.oregon.gov/odot/Business/Procurement/Pages/Archive.aspx"
BID_TABULATIONS_URL = "https://www.oregon.gov/odot/business/procurement/pages/bt.aspx"
BID_ITEM_PRICES_URL = (
    "https://www.oregon.gov/odot/business/pages/average_bid_item_prices.aspx"
)


def clean_text(value: object | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def html_text(value: str | None) -> str:
    if not value:
        return ""
    soup = BeautifulSoup(value, "html.parser")
    return clean_text(soup.get_text(" ", strip=True).replace("\u200b", ""))


def html_links(value: str | None) -> str:
    if not value:
        return ""
    soup = BeautifulSoup(value, "html.parser")
    links = []
    for anchor in soup.find_all("a"):
        href = anchor.get("href")
        if not href:
            continue
        label = clean_text(anchor.get_text(" ", strip=True)) or href.rsplit("/", 1)[-1]
        links.append(f"{label} <{urljoin('https://www.oregon.gov', href)}>")
    return " || ".join(links)


def iso_to_date(value: str | None) -> str:
    value = clean_text(value)
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return value[:10]


def fetch_all_json(url: str, timeout: int) -> list[dict[str, object]]:
    headers = {
        "Accept": "application/json;odata=nometadata",
        "User-Agent": "Mozilla/5.0",
    }
    rows: list[dict[str, object]] = []
    while url:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        rows.extend(data.get("value", []))
        url = data.get("odata.nextLink", "")
    return rows


def read_ordot_index(index_path: Path) -> list[dict[str, str]]:
    with index_path.open(newline="", encoding="utf-8") as file:
        return [
            {key: clean_text(value) for key, value in row.items()}
            for row in csv.DictReader(file)
            if row.get("source_agency") == "ORDOT"
        ]


def build_project_lookup(rows: list[dict[str, object]]) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for row in rows:
        contract_id = clean_text(row.get("Contract_x0020_Number"))
        if not contract_id:
            continue
        county = row.get("County")
        county_text = (
            "; ".join(clean_text(value) for value in county)
            if isinstance(county, list)
            else clean_text(county)
        )
        lookup[contract_id] = {
            "sharepoint_project_id": clean_text(row.get("ID")),
            "odot_call_order": clean_text(row.get("Call_x0020_Number0")),
            "odot_bid_opening_date": iso_to_date(row.get("Call_x0020_Number")),
            "odot_ad_date": iso_to_date(row.get("Ad_x0020_Date")),
            "odot_county": county_text,
            "project_name_enriched": html_text(row.get("Project_x0020_Name")),
            "dbe_goal": html_text(row.get("DBE_x0020_Goal")),
            "dbe_forms_url": html_links(row.get("DBE_x0020_Forms")),
            "dbe_goal_report_url": html_links(row.get("DBE_x0020_Goal_x0020_Report")),
            "sdf_forms_url": html_links(row.get("SDF_x0020_Forms")),
            "notice_of_intent_url": html_links(row.get("Notice_x0020_of_x0020_Intent")),
            "bid_tabulations_url": html_links(row.get("Bid_x0020_Tabulations")),
            "awarded_contract_url": html_links(row.get("Awarded_x0020_Contracts")),
            "letter_of_assent_url": html_links(row.get("Letter_x0020_of_x0020_Assent")),
            "sharepoint_modified": iso_to_date(row.get("Modified")),
        }
    return lookup


def build_summary_lookup(rows: list[dict[str, object]]) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for row in rows:
        bid_date = iso_to_date(row.get("Bid_x0020_Opening_x0020_Date"))
        if not bid_date:
            continue
        lookup[bid_date] = {
            "project_summaries_url": html_links(row.get("Project_x0020_Summaries")),
            "preliminary_bid_results_url": html_links(
                row.get("Prelinary_x0020_Bid_x0020_Result")
            ),
            "acpa_url": html_links(row.get("ACPA")),
        }
    return lookup


def summarize_items(cleaned_path: Path) -> dict[str, str]:
    descriptions: dict[str, Counter[str]] = defaultdict(Counter)
    with cleaned_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            contract_id = clean_text(row.get("contract_id"))
            item = clean_text(row.get("item_description_clean"))
            if not contract_id or not item:
                continue
            if item in {
                "MOBILIZATION",
                "TEMPORARY SIGNS",
                "FLAGGERS",
                "CONSTRUCTION SURVEY WORK",
            }:
                continue
            descriptions[contract_id][item] += 1

    return {
        contract_id: "; ".join(item for item, _ in counts.most_common(8))
        for contract_id, counts in descriptions.items()
    }


def make_description(
    row: dict[str, str], project: dict[str, str], item_summary: str
) -> str:
    title = project.get("project_name_enriched") or row.get("project_name", "")
    pieces = [title]
    county = project.get("odot_county") or row.get("county", "")
    if county:
        pieces.append(f"County: {county}")
    if row.get("region"):
        pieces.append(f"ODOT Region {row['region']}")
    if project.get("dbe_goal"):
        pieces.append(f"DBE goal: {project['dbe_goal']}")
    if item_summary:
        pieces.append(f"Work items include: {item_summary}")
    return clean_text(". ".join(piece.strip(". ") for piece in pieces if piece))


def enrich_rows(rows: list[dict[str, str]], timeout: int) -> list[dict[str, str]]:
    project_lookup = build_project_lookup(fetch_all_json(PROJECT_LIST_API, timeout))
    summary_lookup = build_summary_lookup(fetch_all_json(ACPA_PBR_LIST_API, timeout))
    item_summaries = summarize_items(CLEANED_PATH)

    enriched = []
    for row in rows:
        output = row.copy()
        contract_id = row.get("contract_id", "")
        project = project_lookup.get(contract_id, {})
        summary = summary_lookup.get(row.get("letting_date", ""), {})
        item_summary = item_summaries.get(contract_id, "")

        output.update(project)
        output.update(summary)
        output["inferred_item_work_summary"] = item_summary
        output["sharepoint_project_list_api"] = PROJECT_LIST_API
        output["sharepoint_acpa_pbr_list_api"] = ACPA_PBR_LIST_API
        output["bid_award_url"] = BID_AWARD_URL
        output["archive_url"] = ARCHIVE_URL
        output["source_bid_tabulations_page_url"] = BID_TABULATIONS_URL
        output["source_bid_item_prices_page_url"] = BID_ITEM_PRICES_URL
        output["project_description_enriched"] = make_description(
            row, project, item_summary
        )

        if project:
            output["project_description_source_url"] = ARCHIVE_URL
            output["source_status"] = "sharepoint_project_list"
        else:
            output["project_description_source_url"] = BID_ITEM_PRICES_URL
            output["source_status"] = "fallback_from_ordot_bid_data_items"

        enriched.append(output)
    return enriched


def write_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    added_fields = [
        "sharepoint_project_id",
        "odot_call_order",
        "odot_bid_opening_date",
        "odot_ad_date",
        "odot_county",
        "project_name_enriched",
        "project_description_enriched",
        "dbe_goal",
        "dbe_forms_url",
        "dbe_goal_report_url",
        "sdf_forms_url",
        "notice_of_intent_url",
        "bid_tabulations_url",
        "awarded_contract_url",
        "letter_of_assent_url",
        "project_summaries_url",
        "preliminary_bid_results_url",
        "acpa_url",
        "inferred_item_work_summary",
        "sharepoint_project_list_api",
        "sharepoint_acpa_pbr_list_api",
        "bid_award_url",
        "archive_url",
        "source_bid_tabulations_page_url",
        "source_bid_item_prices_page_url",
        "project_description_source_url",
        "sharepoint_modified",
        "source_status",
    ]
    fieldnames = list(rows[0].keys())
    for field in added_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich ODOT project index rows from ODOT SharePoint procurement lists."
    )
    parser.add_argument("--index-path", type=Path, default=INDEX_PATH)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--timeout", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_ordot_index(args.index_path)
    enriched = enrich_rows(rows, args.timeout)
    write_rows(enriched, args.output_path)

    sharepoint_count = sum(
        row.get("source_status") == "sharepoint_project_list" for row in enriched
    )
    description_count = sum(
        bool(row.get("project_description_enriched")) for row in enriched
    )
    print(f"wrote {args.output_path}")
    print(f"rows: {len(enriched)}")
    print(f"sharepoint matches: {sharepoint_count}")
    print(f"descriptions: {description_count}")


if __name__ == "__main__":
    main()
