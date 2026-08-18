from __future__ import annotations

import argparse
import csv
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


INDEX_PATH = Path("data/processed/project_identifier_index.csv")
CLEANED_PATH = Path("data/processed/MNDOT/mndot_cleaned.csv")
OUTPUT_PATH = Path("data/processed/MNDOT/mndot_index_project_descriptions.csv")

ABSTRACT_URL = "https://transport.dot.state.mn.us/PostLetting/Abstract.aspx"
ABSTRACT_PAGE_URL = "https://www.dot.state.mn.us/bidlet/abstract.html"
ADVERTISEMENTS_URL = "https://www.dot.state.mn.us/bidlet/advertisements.html"


def clean_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def read_mndot_index(index_path: Path) -> list[dict[str, str]]:
    with index_path.open(newline="", encoding="utf-8") as file:
        return [
            {key: clean_text(value) for key, value in row.items()}
            for row in csv.DictReader(file)
            if row.get("source_agency") == "MNDOT"
        ]


def form_values(soup: BeautifulSoup) -> dict[str, str]:
    return {
        input_tag.get("name"): input_tag.get("value", "")
        for input_tag in soup.find_all("input")
        if input_tag.get("name")
    }


def start_contract_search(session: requests.Session, timeout: int) -> BeautifulSoup:
    response = session.get(ABSTRACT_URL, timeout=timeout)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    data = form_values(soup)
    data["ctl00$MainContent$rdAbstractSearch"] = "1"
    data["__EVENTTARGET"] = "ctl00$MainContent$rdAbstractSearch$1"
    data["__EVENTARGUMENT"] = ""

    response = session.post(ABSTRACT_URL, data=data, timeout=timeout)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def parse_abstract_result(html: str, contract_id: str) -> dict[str, str]:
    if "Request Rejected" in html:
        return {"source_status": "request_rejected"}

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="MainContent_gvabstractMenu")
    if table is None:
        return {"source_status": "no_result_table"}

    rows = table.find_all("tr")
    if len(rows) < 2:
        return {"source_status": "no_result"}

    headers = [
        clean_text(cell.get_text(" ", strip=True))
        for cell in rows[0].find_all(["th", "td"])
    ]
    best: dict[str, str] | None = None
    for row in rows[1:]:
        cells = row.find_all(["td", "th"])
        values = [clean_text(cell.get_text(" ", strip=True)) for cell in cells]
        if len(values) != len(headers):
            continue
        record = dict(zip(headers, values, strict=False))
        if record.get("Contract Id") != contract_id:
            continue
        link = row.find("a", string=re.compile("Abstract", re.I))
        record["abstract_csv_url"] = (
            urljoin(ABSTRACT_URL, link.get("href")) if link and link.get("href") else ""
        )
        best = record
        break

    if best is None:
        return {"source_status": "contract_not_found"}

    description = clean_text(best.get("Job Description"))
    return {
        "abstract_letting_date": best.get("Letting Date", ""),
        "abstract_contract_id": best.get("Contract Id", ""),
        "abstract_sp_number": best.get("S.P Number", ""),
        "abstract_district": best.get("District", ""),
        "abstract_posted_date": best.get("Posted Date", ""),
        "project_description_enriched": description,
        "abstract_csv_url": best.get("abstract_csv_url", ""),
        "source_status": "abstract_search"
        if description
        else "abstract_search_missing_description",
    }


def search_contract(
    session: requests.Session,
    soup: BeautifulSoup,
    contract_id: str,
    timeout: int,
) -> tuple[BeautifulSoup, dict[str, str]]:
    data = form_values(soup)
    data["ctl00$MainContent$rdAbstractSearch"] = "1"
    data["ctl00$MainContent$txtAbstract"] = contract_id
    data["ctl00$MainContent$btnBySpDesc"] = "Go!"

    response = session.post(ABSTRACT_URL, data=data, timeout=timeout)
    response.raise_for_status()
    result = parse_abstract_result(response.text, contract_id)
    return BeautifulSoup(response.text, "html.parser"), result


def summarize_items(cleaned_path: Path) -> dict[str, str]:
    descriptions: dict[str, Counter[str]] = defaultdict(Counter)
    with cleaned_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            contract_id = clean_text(row.get("contract_id"))
            item = clean_text(row.get("item_description_clean"))
            if not contract_id or not item:
                continue
            if item in {"MOBILIZATION", "TRAFFIC CONTROL"}:
                continue
            descriptions[contract_id][item] += 1

    return {
        contract_id: "; ".join(item for item, _ in counts.most_common(8))
        for contract_id, counts in descriptions.items()
    }


def enrich_contracts(
    contract_ids: list[str],
    timeout: int,
    pause: float,
) -> dict[str, dict[str, str]]:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "Mozilla/5.0",
            "Referer": ABSTRACT_URL,
        }
    )
    soup = start_contract_search(session, timeout)
    results: dict[str, dict[str, str]] = {}

    for index, contract_id in enumerate(contract_ids, start=1):
        try:
            soup, result = search_contract(session, soup, contract_id, timeout)
            if result.get("source_status") == "request_rejected":
                session = requests.Session()
                session.headers.update(
                    {"User-Agent": "Mozilla/5.0", "Referer": ABSTRACT_URL}
                )
                soup = start_contract_search(session, timeout)
                soup, result = search_contract(session, soup, contract_id, timeout)
        except requests.RequestException as exc:
            result = {"source_status": f"request_error:{type(exc).__name__}"}
            session = requests.Session()
            session.headers.update(
                {"User-Agent": "Mozilla/5.0", "Referer": ABSTRACT_URL}
            )
            try:
                soup = start_contract_search(session, timeout)
            except requests.RequestException:
                pass

        results[contract_id] = result
        if index % 50 == 0 or index == len(contract_ids):
            print(f"enriched {index}/{len(contract_ids)} MnDOT contracts", flush=True)
        if pause:
            time.sleep(pause)

    return results


def enrich_rows(
    rows: list[dict[str, str]], timeout: int, pause: float
) -> list[dict[str, str]]:
    contract_ids = sorted(
        {row.get("contract_id", "") for row in rows if row.get("contract_id")}
    )
    contract_results = enrich_contracts(contract_ids, timeout, pause)
    item_summaries = summarize_items(CLEANED_PATH)

    enriched = []
    for row in rows:
        output = row.copy()
        contract_id = output.get("contract_id", "")
        result = contract_results.get(contract_id, {})
        output.update(result)
        output["abstract_search_url"] = ABSTRACT_URL
        output["abstract_page_url"] = ABSTRACT_PAGE_URL
        output["advertisements_url"] = ADVERTISEMENTS_URL
        output["inferred_item_work_summary"] = item_summaries.get(contract_id, "")

        if not output.get("project_description_enriched"):
            summary = output["inferred_item_work_summary"]
            base = (
                f"MnDOT contract {contract_id}, SP {output.get('project_number', '')}, "
                f"{output.get('county', '')} County."
            )
            if summary:
                base += f" Work items include: {summary}."
            output["project_description_enriched"] = clean_text(base)
            status = output.get("source_status", "no_abstract_description")
            output["source_status"] = f"{status};fallback_from_mndot_bid_tab_items"

        enriched.append(output)

    return enriched


def write_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    added_fields = [
        "abstract_letting_date",
        "abstract_contract_id",
        "abstract_sp_number",
        "abstract_district",
        "abstract_posted_date",
        "project_description_enriched",
        "abstract_csv_url",
        "abstract_search_url",
        "abstract_page_url",
        "advertisements_url",
        "inferred_item_work_summary",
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
        description="Enrich MnDOT project index rows from MnDOT Abstract search."
    )
    parser.add_argument("--index-path", type=Path, default=INDEX_PATH)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--pause", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_mndot_index(args.index_path)
    enriched = enrich_rows(rows, args.timeout, args.pause)
    write_rows(enriched, args.output_path)

    abstract_count = sum(
        row.get("source_status") == "abstract_search" for row in enriched
    )
    description_count = sum(
        bool(row.get("project_description_enriched")) for row in enriched
    )
    print(f"wrote {args.output_path}")
    print(f"rows: {len(enriched)}")
    print(f"abstract matches: {abstract_count}")
    print(f"descriptions: {description_count}")


if __name__ == "__main__":
    main()
