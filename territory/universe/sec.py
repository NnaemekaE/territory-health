"""SEC EDGAR identity, filing index, 8-K events, and annual XBRL facts, through asofkit.

All requests go through asofkit's EdgarClient: a declared User-Agent (SEC_USER_AGENT, or a
generic default with no personal contact), 2 requests per second per process, a gitignored
disk cache under cache/sec, and SEC hosts only.

The SEC ticker file (`https://www.sec.gov/files/company_tickers.json`) is requested once. It
may be refused (403) with the generic User-Agent. The build handles both outcomes and records
which one happened in data/public/MANIFEST.json (the committed build loaded it: "ok"). When it
is refused, the candidate CIK list comes from Wikidata (P5531) and every ticker, name, and
address comes from the data.sec.gov submissions JSON instead (docs/VERIFICATION.md). Setting
SEC_USER_AGENT to your own name and contact makes a refusal less likely.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from asofkit import (
    EdgarClient,
    EdgarError,
    SecHttpError,
    cik10,
    entity_id_for_cik,
    entity_row,
    events_from_filings,
    facts_from_companyfacts,
    filings_frame,
    pages_needed,
)
from asofkit.edgar import submissions_url
from territory.config import (
    APP_NAME,
    CACHE,
    SEC_EVENTS_FROM,
    SEC_EVENTS_TO,
    SEC_HISTORY_SINCE,
    SEC_PERIOD_FROM,
    SEC_PERIOD_TO,
)
from territory.text import clean

TICKER_FILE_URL = "https://www.sec.gov/files/company_tickers.json"
ANNUAL_FORMS = ("10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A", "10-KT")
DURATION_ATTRS = ("revenue", "operating_income", "sga", "rnd", "capex")


def make_client(offline: bool | None = None, refresh: bool = False) -> EdgarClient:
    return EdgarClient(app_name=APP_NAME, cache_dir=CACHE / "sec", offline=offline, refresh=refresh)


def try_ticker_file(client: EdgarClient) -> tuple[str, pd.DataFrame | None]:
    """Return (outcome, frame). The frame is None when the SEC refuses the request.

    Every row carries the file's retrieval time, which the identity freshness rule reads for
    registrants known only from this file."""
    try:
        data, retrieved_at = client.get_json(TICKER_FILE_URL)
    except EdgarError as exc:
        return f"refused: {type(exc).__name__}: {str(exc)[:160]}", None
    rows = [
        {
            "cik": cik10(v["cik_str"]),
            "ticker": str(v["ticker"]).upper(),
            "title": v["title"],
            "retrieved_at": retrieved_at,
        }
        for v in data.values()
    ]
    return "ok", pd.DataFrame(rows)


@dataclass
class SecCompany:
    identity: dict[str, Any]
    filings: pd.DataFrame
    events: pd.DataFrame
    facts: pd.DataFrame
    pages_fetched: list[str] = field(default_factory=list)
    companyfacts_status: str = "ok"


def filer_status(category: str) -> str:
    """Map the submissions `category` string to a 10-K deadline class."""
    c = (category or "").lower()
    if "large accelerated" in c:
        return "large_accelerated"
    if "accelerated" in c and "non-accelerated" not in c:
        return "accelerated"
    return "other"


def identity_row(sub: dict[str, Any], retrieved_at: pd.Timestamp) -> dict[str, Any]:
    base = entity_row(sub)
    biz = (sub.get("addresses") or {}).get("business") or {}
    former = [clean(f.get("name", "")) for f in sub.get("formerNames") or []]
    return {
        "entity_id": base["entity_id"],
        "cik": base["cik"],
        "name": clean(sub.get("name", "")),
        "former_names": json.dumps(former),
        "sic": base["sic"] or "",
        "sic_description": clean(sub.get("sicDescription", "")),
        "entity_type": sub.get("entityType") or "",
        "category": clean(str(sub.get("category") or "").replace("<br>", "; ")),
        "filer_status": filer_status(str(sub.get("category") or "")),
        "fiscal_year_end": str(sub.get("fiscalYearEnd") or ""),
        "state_of_incorporation": sub.get("stateOfIncorporation") or "",
        "city": clean(biz.get("city", "")),
        "state_or_country": biz.get("stateOrCountry") or "",
        "country": base["country"] or "",
        "tickers": json.dumps([str(t).upper() for t in sub.get("tickers") or []]),
        "exchanges": json.dumps([str(e) for e in sub.get("exchanges") or []]),
        "website": clean(sub.get("website", "")),
        "sec_lei": sub.get("lei") or "",
        "source_url": submissions_url(base["cik"]),
        "retrieved_at": retrieved_at,
    }


def annual_facts(facts: pd.DataFrame) -> pd.DataFrame:
    """Fiscal-year duration facts (350 to 380 days) for the five flow attributes."""
    if facts.empty:
        return facts
    start = pd.to_datetime(facts["period_start"])
    end = pd.to_datetime(facts["period_end"])
    days = (end - start).dt.days
    keep = facts["attribute"].isin(DURATION_ATTRS) & days.between(350, 380)
    return facts.loc[keep].reset_index(drop=True)


def fetch_sec_company(client: EdgarClient, cik: str) -> SecCompany:
    """Submissions (with paged history when needed), 8-K events, annual XBRL facts.

    A company without XBRL company facts (HTTP 404) keeps its filings and events; its
    `companyfacts_status` says why facts are empty.
    """
    sub, sub_at = client.submissions(cik)
    names = pages_needed(sub, SEC_HISTORY_SINCE)
    pages = [client.submissions_page(n)[0] for n in names]
    filings = filings_frame(sub, pages)
    events = events_from_filings(
        filings, retrieved_at=sub_at, start=SEC_EVENTS_FROM, end=SEC_EVENTS_TO
    )
    status = "ok"
    try:
        cf, cf_at = client.companyfacts(cik)
        facts, _ = facts_from_companyfacts(
            cf, filings, retrieved_at=cf_at, period_from=SEC_PERIOD_FROM, period_to=SEC_PERIOD_TO
        )
        facts = annual_facts(facts)
    except SecHttpError as exc:
        if exc.status != 404:
            raise
        status = "no companyfacts (HTTP 404)"
        facts = pd.DataFrame()
    keep_forms = filings["form"].isin(ANNUAL_FORMS + ("10-Q", "10-Q/A", "8-K", "6-K"))
    recent = filings["filing_date"] >= SEC_HISTORY_SINCE
    return SecCompany(
        identity=identity_row(sub, sub_at),
        filings=filings.loc[keep_forms & recent].reset_index(drop=True),
        events=events,
        facts=facts,
        pages_fetched=names,
        companyfacts_status=status,
    )


__all__ = [
    "ANNUAL_FORMS",
    "SecCompany",
    "entity_id_for_cik",
    "fetch_sec_company",
    "filer_status",
    "make_client",
    "try_ticker_file",
]
