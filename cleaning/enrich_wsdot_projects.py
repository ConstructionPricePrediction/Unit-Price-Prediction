from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests
from bs4 import BeautifulSoup


INDEX_PATH = Path("data/processed/project_identifier_index.csv")
CLEANED_PATH = Path("data/processed/WSDOT/wsdot_cleaned.csv")
OUTPUT_PATH = Path("data/processed/WSDOT/wsdot_index_project_descriptions.csv")

CONTRACT_ARCHIVE_URL = "https://ftp.wsdot.wa.gov/contracts/"
UBA_URL = "https://wsdot.wa.gov/biz/contaa/uba/"
CONTRACT_DOCUMENTS_ARCHIVE_URL = (
    "https://wsdot.wa.gov/business-wsdot/contracts/about-public-works-contracts/"
    "public-works-contract-history/contract-documents-archive"
)


def clean_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def norm_contract(value: str) -> str:
    value = clean_text(value)
    if value in {"", "(-)", "00000", "000000"}:
        return ""
    return value.lstrip("0") or value


def archive_prefix(name: str) -> str:
    match = re.match(r"\s*([0-9A-Za-z]+)", name)
    return match.group(1).upper() if match else ""


def humanize_title(name: str, matched_key: str) -> str:
    title = clean_text(unquote(name))
    if matched_key and title.upper().startswith(matched_key.upper()):
        title = title[len(matched_key) :]
    title = re.sub(r"^[\s_\-,]+", "", title)
    title = title.replace("_", " ").replace("-", " ")
    title = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", title)
    title = re.sub(r"(?<=[A-Za-z])(?=[0-9])", " ", title)
    title = re.sub(r"(?<=[0-9])(?=[A-Za-z])", " ", title)
    return clean_text(title)


def read_wsdot_index(index_path: Path) -> list[dict[str, str]]:
    with index_path.open(newline="", encoding="utf-8") as file:
        return [
            {key: clean_text(value) for key, value in row.items()}
            for row in csv.DictReader(file)
            if row.get("source_agency") == "WSDOT"
        ]


def fetch_archive_dirs(timeout: int) -> dict[str, dict[str, str]]:
    response = requests.get(CONTRACT_ARCHIVE_URL, timeout=timeout)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    by_prefix: dict[str, dict[str, str]] = {}
    for anchor in soup.find_all("a"):
        href = anchor.get("href") or ""
        if not href.startswith("/contracts/") or href == "/contracts/":
            continue
        directory_name = unquote(anchor.get_text(strip=True).rstrip("/"))
        prefix = archive_prefix(directory_name)
        if not prefix:
            continue
        by_prefix[prefix] = {
            "archive_directory_name": directory_name,
            "contract_archive_url": urljoin(CONTRACT_ARCHIVE_URL, href),
        }
    return by_prefix


def fetch_plans_specs_links(archive_url: str, timeout: int) -> dict[str, str]:
    result = {
        "plans_specs_url": "",
        "plans_specs_files": "",
    }
    if not archive_url:
        return result

    try:
        response = requests.get(archive_url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException:
        return result

    soup = BeautifulSoup(response.text, "html.parser")
    plans_href = ""
    for anchor in soup.find_all("a"):
        text = clean_text(anchor.get_text(" ", strip=True)).lower()
        href = anchor.get("href") or ""
        if "plans" in text and "spec" in text:
            plans_href = href
            break
    if not plans_href:
        return result

    plans_url = urljoin(CONTRACT_ARCHIVE_URL, plans_href)
    result["plans_specs_url"] = plans_url

    try:
        plans_response = requests.get(plans_url, timeout=timeout)
        plans_response.raise_for_status()
    except requests.RequestException:
        return result

    files = []
    plans_soup = BeautifulSoup(plans_response.text, "html.parser")
    for anchor in plans_soup.find_all("a"):
        href = anchor.get("href") or ""
        text = clean_text(unquote(anchor.get_text(" ", strip=True)))
        if href.lower().endswith((".pdf", ".zip", ".doc", ".docx")):
            files.append(f"{text} <{urljoin(CONTRACT_ARCHIVE_URL, href)}>")
    result["plans_specs_files"] = " || ".join(files)
    return result


def summarize_items(cleaned_path: Path) -> dict[tuple[str, str], str]:
    descriptions: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    with cleaned_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            contract_id = clean_text(row.get("contract_id"))
            job_number = clean_text(row.get("job_number"))
            description = clean_text(row.get("item_description_clean"))
            if not description:
                continue
            if description in {"MOBILIZATION", "TRAFFIC CONTROL"}:
                continue
            descriptions[(contract_id, job_number)][description] += 1

    summaries: dict[tuple[str, str], str] = {}
    for key, counts in descriptions.items():
        top_items = [item for item, _ in counts.most_common(8)]
        summaries[key] = "; ".join(top_items)
    return summaries


def match_archive(
    row: dict[str, str], archive_dirs: dict[str, dict[str, str]]
) -> tuple[str, dict[str, str]]:
    keys = []
    job_number = clean_text(row.get("job_number")).upper()
    contract_id = norm_contract(row.get("contract_id", "")).upper()
    if job_number:
        keys.append(job_number)
    if contract_id:
        keys.append(contract_id)

    for key in keys:
        if key in archive_dirs:
            return key, archive_dirs[key]
    return "", {}


def enrich_rows(
    rows: list[dict[str, str]], timeout: int, scrape_plans: bool
) -> list[dict[str, str]]:
    archive_dirs = fetch_archive_dirs(timeout)
    item_summaries = summarize_items(CLEANED_PATH)
    plans_cache: dict[str, dict[str, str]] = {}

    enriched = []
    for index, row in enumerate(rows, start=1):
        matched_key, archive = match_archive(row, archive_dirs)
        output = row.copy()
        item_summary = item_summaries.get(
            (row.get("contract_id", ""), row.get("job_number", "")), ""
        )

        output["source_dataset_url"] = UBA_URL
        output["contract_documents_archive_url"] = CONTRACT_DOCUMENTS_ARCHIVE_URL
        output["contract_archive_url"] = archive.get("contract_archive_url", "")
        output["archive_directory_name"] = archive.get("archive_directory_name", "")
        output["matched_archive_key"] = matched_key
        output["inferred_item_work_summary"] = item_summary

        if archive:
            project_title = humanize_title(
                archive["archive_directory_name"], matched_key
            )
            output["project_name_enriched"] = project_title
            output["project_description_enriched"] = project_title
            output["project_description_source_url"] = archive["contract_archive_url"]
            output["source_status"] = "archive_directory_title"

            if scrape_plans:
                if archive["contract_archive_url"] not in plans_cache:
                    plans_cache[archive["contract_archive_url"]] = (
                        fetch_plans_specs_links(
                            archive["contract_archive_url"], timeout
                        )
                    )
                output.update(plans_cache[archive["contract_archive_url"]])
        else:
            label = f"WSDOT {row.get('region', '')} contract {row.get('contract_id', '')} / job {row.get('job_number', '')}"
            if item_summary:
                description = f"{label}. Work items include: {item_summary}."
            else:
                description = label
            output["project_name_enriched"] = ""
            output["project_description_enriched"] = clean_text(description)
            output["project_description_source_url"] = UBA_URL
            output["source_status"] = "fallback_from_wsdot_unit_price_items"
            output["plans_specs_url"] = ""
            output["plans_specs_files"] = ""

        enriched.append(output)
        if index % 100 == 0:
            print(f"enriched {index}/{len(rows)} WSDOT projects", flush=True)

    return enriched


def write_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    added_fields = [
        "project_name_enriched",
        "project_description_enriched",
        "inferred_item_work_summary",
        "source_dataset_url",
        "contract_documents_archive_url",
        "contract_archive_url",
        "archive_directory_name",
        "matched_archive_key",
        "plans_specs_url",
        "plans_specs_files",
        "project_description_source_url",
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
        description="Enrich WSDOT project index rows from the public contract archive."
    )
    parser.add_argument("--index-path", type=Path, default=INDEX_PATH)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument(
        "--skip-plans",
        action="store_true",
        help="Skip scraping Plans&Specs file listings for matched archive directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_wsdot_index(args.index_path)
    enriched = enrich_rows(rows, args.timeout, not args.skip_plans)
    write_rows(enriched, args.output_path)

    archive_count = sum(
        row.get("source_status") == "archive_directory_title" for row in enriched
    )
    description_count = sum(
        bool(row.get("project_description_enriched")) for row in enriched
    )
    print(f"wrote {args.output_path}")
    print(f"rows: {len(enriched)}")
    print(f"archive matches: {archive_count}")
    print(f"descriptions: {description_count}")


if __name__ == "__main__":
    main()
