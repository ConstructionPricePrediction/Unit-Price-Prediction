from __future__ import annotations

import argparse
import csv
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


INDEX_PATH = Path("data/processed/project_identifier_index.csv")
OUTPUT_PATH = Path("data/processed/KDOT/kdot_index_project_descriptions.csv")

PROPOSAL_URL_TEMPLATE = (
    "https://kdotapp.ksdot.gov/burconsmain/contracts/Proposals/{contract_id}.pdf"
)
PROPOSAL_INFO_URL = "https://kdotapp.ksdot.gov/Proposal/Proposal.aspx"


def clean_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def extract_between(text: str, start_pattern: str, end_pattern: str) -> str:
    match = re.search(start_pattern + r"(.*?)" + end_pattern, text, flags=re.I | re.S)
    return clean_text(match.group(1)) if match else ""


def parse_proposal_text(text: str) -> dict[str, str]:
    compact = clean_text(text)

    project_header = re.search(
        r"Project No\.\s+(.+?)\s+Contract No\.\s+([0-9]+)", compact, flags=re.I
    )
    contract_id = ""
    project_header_text = ""
    if project_header:
        project_header_text = clean_text(project_header.group(1))
        contract_id = clean_text(project_header.group(2))

    contract_id_match = re.search(r"Contract ID:\s*([0-9]+)", compact, flags=re.I)
    if contract_id_match:
        contract_id = clean_text(contract_id_match.group(1))

    letting_match = re.search(r"Letting\s+([0-9]{2}/[0-9]{2}/[0-9]{4})", compact)
    letting_date = letting_match.group(1) if letting_match else ""

    project_no = ""
    federal_project_number = ""
    project_block = extract_between(
        compact,
        r"said work known as Project No\.:",
        r"The general scope, location and net length are:",
    )
    if project_block:
        pieces = [
            clean_text(piece) for piece in project_block.split("/") if clean_text(piece)
        ]
        project_no = pieces[0] if pieces else ""
        federal_project_number = pieces[1] if len(pieces) > 1 else ""
    elif project_header_text:
        project_no = project_header_text

    scope = extract_between(
        compact,
        r"The general scope, location and net length are:",
        r"2\.\s+This is the Proposal of",
    )
    if not scope:
        scope = extract_between(
            compact,
            r"PROJECT DESCRIPTION",
            r"CONTRACT TIME IN WORKING DAYS",
        )

    working_days = ""
    days_match = re.search(
        r"complete the work within\s+_*\s*([0-9]+)\s*_*\s+working days",
        compact,
        flags=re.I,
    )
    if days_match:
        working_days = days_match.group(1)
    elif not working_days:
        cover_days_match = re.search(
            r"CONTRACT TIME IN WORKING DAYS\s*\(?\s*([0-9]+)\s*\)?",
            compact,
            flags=re.I,
        )
        if cover_days_match:
            working_days = cover_days_match.group(1)

    funding_source = ""
    funding_match = re.search(
        r"The funding source for this Project is\s+([^\.]+)\.", compact, flags=re.I
    )
    if funding_match:
        funding_source = clean_text(funding_match.group(1))
    elif not funding_source:
        cover_funding_match = re.search(r"FUND TYPE:\s*([A-Z/ ]+)", compact, flags=re.I)
        if cover_funding_match:
            funding_source = clean_text(cover_funding_match.group(1))

    return {
        "proposal_contract_id": contract_id,
        "proposal_letting_date": letting_date,
        "proposal_project_no": project_no,
        "federal_project_number": federal_project_number,
        "project_description_enriched": scope,
        "working_days": working_days,
        "funding_source": funding_source,
    }


def download_pdf(
    contract_id: str, timeout: int
) -> tuple[Path | None, tempfile.TemporaryDirectory[str] | None, str, str]:
    url = PROPOSAL_URL_TEMPLATE.format(contract_id=contract_id)
    tempdir: tempfile.TemporaryDirectory[str] | None = None
    try:
        response = requests.get(url, timeout=(10, timeout), stream=True)
    except requests.RequestException as exc:
        return None, None, url, f"request_error:{type(exc).__name__}"

    content_type = response.headers.get("content-type", "")
    if response.status_code != 200:
        response.close()
        return None, None, url, f"http_{response.status_code}"

    try:
        tempdir = tempfile.TemporaryDirectory()
        pdf_path = Path(tempdir.name) / f"{contract_id}.pdf"
        with pdf_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 128):
                if chunk:
                    file.write(chunk)
    except requests.RequestException as exc:
        if tempdir is not None:
            tempdir.cleanup()
        return None, None, url, f"download_error:{type(exc).__name__}"
    finally:
        response.close()

    if "pdf" not in content_type.lower() and pdf_path.read_bytes()[:4] != b"%PDF":
        tempdir.cleanup()
        return None, None, url, f"not_pdf:{content_type}"
    return pdf_path, tempdir, url, ""


def pdf_to_text(pdf_path: Path, first_page: int, last_page: int) -> str:
    text_path = pdf_path.with_suffix(".txt")
    subprocess.run(
        [
            "pdftotext",
            "-layout",
            "-f",
            str(first_page),
            "-l",
            str(last_page),
            str(pdf_path),
            str(text_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return text_path.read_text(errors="replace")


def read_kdot_index(index_path: Path) -> list[dict[str, str]]:
    with index_path.open(newline="", encoding="utf-8") as file:
        return [
            {key: clean_text(value) for key, value in row.items()}
            for row in csv.DictReader(file)
            if row.get("source_agency") == "KDOT"
        ]


def enrich_contract(contract_id: str, timeout: int) -> tuple[str, dict[str, str]]:
    pdf_path, tempdir, source_pdf_url, error = download_pdf(contract_id, timeout)
    parsed = {
        "proposal_pdf_url": source_pdf_url,
        "proposal_info_url": PROPOSAL_INFO_URL,
        "source_status": "ok" if not error else error,
    }
    try:
        if pdf_path is not None:
            try:
                parsed.update(parse_proposal_text(pdf_to_text(pdf_path, 1, 3)))
            except (subprocess.SubprocessError, OSError) as exc:
                parsed["source_status"] = f"parse_error:{type(exc).__name__}"
    finally:
        if tempdir is not None:
            tempdir.cleanup()
    return contract_id, parsed


def enrich_rows(
    rows: list[dict[str, str]], timeout: int, workers: int
) -> list[dict[str, str]]:
    contracts = sorted(
        {row.get("contract_id", "") for row in rows if row.get("contract_id")}
    )
    cache: dict[str, dict[str, str]] = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(enrich_contract, contract_id, timeout): contract_id
            for contract_id in contracts
        }
        for index, future in enumerate(as_completed(futures), start=1):
            contract_id, parsed = future.result()
            cache[contract_id] = parsed
            if index % 50 == 0 or index == len(contracts):
                print(f"enriched {index}/{len(contracts)} KDOT contracts", flush=True)

    enriched: list[dict[str, str]] = []
    for row in rows:
        output = row.copy()
        output.update(cache.get(row.get("contract_id", ""), {}))
        enriched.append(output)

    return enriched


def write_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    added_fields = [
        "proposal_contract_id",
        "proposal_letting_date",
        "proposal_project_no",
        "federal_project_number",
        "project_description_enriched",
        "working_days",
        "funding_source",
        "proposal_pdf_url",
        "proposal_info_url",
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
        description="Enrich KDOT project index rows from proposal PDFs."
    )
    parser.add_argument("--index-path", type=Path, default=INDEX_PATH)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_kdot_index(args.index_path)
    enriched = enrich_rows(rows, args.timeout, args.workers)
    write_rows(enriched, args.output_path)

    ok_count = sum(row.get("source_status") == "ok" for row in enriched)
    description_count = sum(
        bool(row.get("project_description_enriched")) for row in enriched
    )
    print(f"wrote {args.output_path}")
    print(f"rows: {len(enriched)}")
    print(f"source ok: {ok_count}")
    print(f"descriptions: {description_count}")


if __name__ == "__main__":
    main()
