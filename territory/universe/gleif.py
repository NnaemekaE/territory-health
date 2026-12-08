"""GLEIF LEI records and Level 2 relationship records (CC0) from api.gleif.org.

GLEIF's API documentation (https://api.gleif.org/docs) states a limit of 60 requests per
minute per user. The client stays at 0.8 requests per second (48 per minute) and caches
every response under cache/gleif.

Relationship date fields (checked on the live API, docs/VERIFICATION.md):
- `relationship.periods[]` with `startDate`, `endDate`, and `type` (RELATIONSHIP_PERIOD,
  ACCOUNTING_PERIOD): when the relationship held in the world.
- `registration.initialRegistrationDate`, `lastUpdateDate`, `nextRenewalDate`, `status`
  (PUBLISHED, LAPSED, ...): when the record entered and last changed in the GLEIF system.
- `validFrom`, `validTo`: the validity window of the served version of the record.

The API serves only the current version of a record. The earliest moment this exact content
was public is therefore not known, so `known_at` is the later of `lastUpdateDate` and
`validFrom`. That can only make a hierarchy fact appear later than it really became public,
never earlier, so it is as-of safe.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from territory.config import GLEIF_RATE_PER_SECOND
from territory.text import clean
from territory.universe.http import FetchError, PoliteClient, default_user_agent

BASE = "https://api.gleif.org/api/v1"
PAGE_SIZE = 200
# The API refuses page-based queries past 10,000 results (page number x page size).
MAX_PAGE_NUMBER = 10_000 // PAGE_SIZE


def make_client(offline: bool | None = None, refresh: bool = False) -> PoliteClient:
    return PoliteClient(
        name="gleif",
        allowed_hosts=frozenset({"api.gleif.org"}),
        rate_per_second=GLEIF_RATE_PER_SECOND,
        user_agent=default_user_agent("GLEIF_USER_AGENT"),
        offline=offline,
        refresh=refresh,
    )


def _ts(s: Any) -> pd.Timestamp | None:
    if not s:
        return None
    return (
        pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")
    )


def _link_kind(rel: dict | None) -> str:
    links = (rel or {}).get("links", {})
    if "relationship-record" in links or "lei-record" in links:
        return "relationship"
    if "reporting-exception" in links:
        return "exception"
    return "none"


def record_row(rec: dict) -> dict[str, Any]:
    a = rec["attributes"]
    ent = a["entity"]
    reg = a["registration"]
    rels = rec.get("relationships", {})
    other = [clean(n.get("name", "")) for n in ent.get("otherNames", []) or []]
    other += [clean(n.get("name", "")) for n in ent.get("transliteratedOtherNames", []) or []]
    legal = ent.get("legalAddress") or {}
    hq = ent.get("headquartersAddress") or {}
    return {
        "lei": a["lei"],
        "legal_name": clean(ent["legalName"]["name"]),
        "other_names": [n for n in other if n],
        "legal_city": clean(legal.get("city", "")),
        "legal_region": clean(legal.get("region", "") or ""),
        "legal_country": legal.get("country", "") or "",
        "hq_city": clean(hq.get("city", "")),
        "hq_country": hq.get("country", "") or "",
        "category": ent.get("category") or "",
        "entity_status": ent.get("status") or "",
        "registration_status": reg.get("status") or "",
        "initial_registration_date": _ts(reg.get("initialRegistrationDate")),
        "last_update_date": _ts(reg.get("lastUpdateDate")),
        "next_renewal_date": _ts(reg.get("nextRenewalDate")),
        "corroboration_level": reg.get("corroborationLevel") or "",
        "ultimate_parent_link": _link_kind(rels.get("ultimate-parent")),
        "direct_parent_link": _link_kind(rels.get("direct-parent")),
        "source_url": f"https://search.gleif.org/#/record/{a['lei']}",
    }


def _periods(raw: Any) -> list[dict]:
    """`periods` is usually a list, but some live records serve an object keyed by index
    ("0", "1", ...). Accept both shapes; ignore anything else."""
    if isinstance(raw, dict):
        raw = [raw[k] for k in sorted(raw, key=lambda k: int(k) if str(k).isdigit() else 0)]
    if not isinstance(raw, list):
        return []
    return [p for p in raw if isinstance(p, dict)]


def relationship_row(rec: dict) -> dict[str, Any]:
    a = rec["attributes"]
    rel = a["relationship"]
    reg = a["registration"]
    start = None
    for p in _periods(rel.get("periods")):
        if p.get("type") == "RELATIONSHIP_PERIOD":
            start = _ts(p.get("startDate"))
    last_update = _ts(reg.get("lastUpdateDate"))
    valid_from = _ts(a.get("validFrom"))
    candidates = [t for t in (last_update, valid_from) if t is not None]
    return {
        "child_lei": rel["startNode"]["id"],
        "parent_lei": rel["endNode"]["id"],
        "relationship_type": rel.get("type") or "",
        "relationship_status": rel.get("status") or "",
        "registration_status": reg.get("status") or "",
        "initial_registration_date": _ts(reg.get("initialRegistrationDate")),
        "last_update_date": last_update,
        "next_renewal_date": _ts(reg.get("nextRenewalDate")),
        "valid_from": valid_from,
        "relationship_start": start,
        "corroboration_level": reg.get("corroborationLevel") or "",
        "known_at": max(candidates) if candidates else None,
    }


def records_by_lei(client: PoliteClient, leis: Iterable[str], batch: int = 100) -> list[dict]:
    leis = sorted({x for x in leis if x})
    out: list[dict] = []
    for i in range(0, len(leis), batch):
        chunk = leis[i : i + batch]
        data, _ = client.get_json(
            f"{BASE}/lei-records",
            {"filter[lei]": ",".join(chunk), "page[size]": str(PAGE_SIZE)},
        )
        out.extend(data.get("data", []))
    return out


def _paged(client: PoliteClient, url: str, params: dict[str, str], max_pages: int) -> list[dict]:
    out: list[dict] = []
    for page in range(1, max_pages + 1):
        p = dict(params, **{"page[size]": str(PAGE_SIZE), "page[number]": str(page)})
        data, _ = client.get_json(url, p)
        out.extend(data.get("data", []))
        last = data.get("meta", {}).get("pagination", {}).get("lastPage", 1)
        if page >= last:
            break
    return out


def ultimate_children(client: PoliteClient, lei: str, max_pages: int) -> list[dict]:
    return _paged(client, f"{BASE}/lei-records/{lei}/ultimate-children", {}, max_pages)


def ultimate_child_relationships(client: PoliteClient, lei: str, max_pages: int) -> list[dict]:
    return _paged(client, f"{BASE}/lei-records/{lei}/ultimate-child-relationships", {}, max_pages)


def ultimate_parent_relationship(client: PoliteClient, lei: str) -> dict | None:
    try:
        data, _ = client.get_json(f"{BASE}/lei-records/{lei}/ultimate-parent-relationship")
    except FetchError as exc:
        if exc.status == 404:
            return None
        raise
    rec = data.get("data")
    return rec if isinstance(rec, dict) else None


def country_page(client: PoliteClient, country: str, page: int) -> tuple[list[dict], int]:
    data, _ = client.get_json(
        f"{BASE}/lei-records",
        {
            "filter[entity.legalAddress.country]": country,
            "filter[entity.category]": "GENERAL",
            "filter[entity.status]": "ACTIVE",
            "page[size]": str(PAGE_SIZE),
            "page[number]": str(page),
        },
    )
    last = int(data.get("meta", {}).get("pagination", {}).get("lastPage", 1))
    return data.get("data", []), last


def fulltext_total(client: PoliteClient, text: str) -> int:
    data, _ = client.get_json(f"{BASE}/lei-records", {"filter[fulltext]": text, "page[size]": "1"})
    return int(data.get("meta", {}).get("pagination", {}).get("total", 0))
