"""The slot model: five things a seller needs to know about an account, as of one instant.

- identity: filled from an SEC registrant record, a GLEIF LEI record, or Wikidata
  identifiers. Never known none.
- annual_financials: the newest fiscal-year XBRL fact, or an annual report filing. Never
  known none. Only SEC sources are read, so "missing" for a company that does not file with
  the SEC means "not in the sources this tool reads", not "no public financials": many such
  companies file accounts with a national registry, which this tool does not check.
- leadership_12m: 8-K Item 5.02 in the 12 months before the as-of instant. Known none: an
  SEC 8-K filer that filed no Item 5.02.
- event_90d: any 8-K item in the 90 days before the as-of instant. Known none: an SEC 8-K
  filer that filed no 8-K.
- hierarchy: the GLEIF ultimate-parent relationship. Known none: a GLEIF reporting
  exception instead of a parent.

A slot is FILLED (a value), KNOWN_NONE (a source covers it and reports nothing), or MISSING
(no source covers it). Only rows public by the as-of instant are used: events and facts
come from asofkit's `asof()`, filings and GLEIF relationships are filtered on `known_at`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from asofkit import AsOfStore
from territory.config import (
    AS_OF,
    EVENT_WINDOW_DAYS,
    LEADERSHIP_WINDOW_DAYS,
    PUBLIC,
    SLOTS,
)
from territory.universe.build import FILES

FILLED, KNOWN_NONE, MISSING = "filled", "known_none", "missing"
# Reasons a slot is missing that more than one slot shares.
NOT_SEC_FILER = "not an SEC filer; national registries not checked"
OUTSIDE_POOL = "SEC filer outside the fetched pool"
NO_8K_NOT_SEC = "not an SEC filer, so no 8-K stream"
NO_8K_IN_POOL = "SEC filer without 8-K filings (files 6-K or nothing)"
ANNUAL = ("10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A", "10-KT")
DOMESTIC = ("10-K", "10-Q", "10-K/A", "10-Q/A")


@dataclass
class PublicFacts:
    """Everything the slot model reads, already restricted to known_at <= as_of."""

    as_of: pd.Timestamp
    events: pd.DataFrame
    facts: pd.DataFrame
    filings: pd.DataFrame
    universe: pd.DataFrame


def load_public_facts(uni: pd.DataFrame, as_of: pd.Timestamp = AS_OF, public=PUBLIC) -> PublicFacts:
    store = AsOfStore.from_parquet(
        events=public / FILES["sec_events"], facts=public / FILES["sec_facts"]
    )
    view = store.asof(None, as_of)
    store.close()
    filings = pd.read_parquet(public / FILES["sec_filings"])
    filings = filings[filings["known_at"].notna() & (filings["known_at"] <= as_of)]
    return PublicFacts(as_of, view.events, view.facts, filings.reset_index(drop=True), uni)


def _money(v: float) -> str:
    a = abs(v)
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{'-' if v < 0 else ''}${a / div:.1f}{unit}"
    return f"${v:,.0f}"


def entity_slots(entity_id: str, pf: PublicFacts, index: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per slot for one entity."""
    u = index["universe"].get(entity_id)
    if u is None:
        return [_slot(s, MISSING, "entity not in the universe") for s in SLOTS]
    t = pf.as_of
    ev = index["events"].get(entity_id, pf.events.iloc[0:0])
    fa = index["facts"].get(entity_id, pf.facts.iloc[0:0])
    fi = index["filings"].get(entity_id, pf.filings.iloc[0:0])
    in_pool = bool(u["in_sec_pool"])
    sources = json.loads(u["sources"])
    out = []

    # identity
    if in_pool or "sec_tickers" in sources:
        out.append(
            _slot(
                "identity",
                FILLED,
                f"SEC registrant, CIK {u['cik']}",
                source="sec",
                url=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={u['cik']}",
                retrieved_at=u["sec_retrieved_at"],
            )
        )
    elif u["lei"]:
        out.append(
            _slot(
                "identity",
                FILLED,
                f"LEI {u['lei']}",
                source="gleif",
                url=f"https://search.gleif.org/#/record/{u['lei']}",
            )
        )
    elif u["cik"]:
        out.append(
            _slot(
                "identity",
                FILLED,
                f"CIK {u['cik']} (from Wikidata)",
                source="wikidata",
                url=f"https://www.wikidata.org/wiki/{u['qid']}",
            )
        )
    else:
        out.append(_slot("identity", MISSING, "no registry identifier"))

    # annual financials
    annual = fi[fi["form"].isin(ANNUAL)]
    form_of = dict(zip(annual["accession"], annual["form"], strict=True))
    latest_form = annual.sort_values("known_at").iloc[-1]["form"] if len(annual) else None
    if in_pool and len(fa):
        newest = fa.sort_values(["period_end", "known_at"]).iloc[-1]
        same = fa[fa["period_end"] == newest["period_end"]]
        rev = same[same["attribute"] == "revenue"]
        shown = (rev if len(rev) else same).sort_values("known_at").iloc[-1]
        out.append(
            _slot(
                "annual_financials",
                FILLED,
                f"{shown['attribute']} {_money(float(shown['value']))}, fiscal year ending "
                f"{pd.Timestamp(shown['period_end']).date()}",
                source="sec",
                url=shown["source_url"],
                known_at=shown["known_at"],
                period_end=pd.Timestamp(shown["period_end"]),
                form=form_of.get(shown["accession"], latest_form),
            )
        )
    elif in_pool and len(annual):
        f = annual.sort_values("known_at").iloc[-1]
        out.append(
            _slot(
                "annual_financials",
                FILLED,
                f"{f['form']} for period {f['report_date']} (values not parsed)",
                source="sec",
                url=f["source_url"],
                known_at=f["known_at"],
                period_end=pd.Timestamp(f["report_date"]) if f["report_date"] else None,
                form=f["form"],
            )
        )
    elif u["cik"] and not in_pool:
        out.append(_slot("annual_financials", MISSING, OUTSIDE_POOL))
    elif in_pool:
        out.append(_slot("annual_financials", MISSING, "no annual report on file since 2024"))
    else:
        out.append(_slot("annual_financials", MISSING, NOT_SEC_FILER))

    # 8-K event slots: covered only for SEC 8-K filers in the pool
    files_8k = in_pool and bool(len(fi[fi["form"].isin(DOMESTIC + ("8-K",))]))
    if u["cik"] and not in_pool:
        no_stream = OUTSIDE_POOL
    elif not in_pool:
        no_stream = NO_8K_NOT_SEC
    else:
        no_stream = NO_8K_IN_POOL
    for slot, window, items, what in (
        ("leadership_12m", LEADERSHIP_WINDOW_DAYS, {"5.02"}, "Item 5.02"),
        ("event_90d", EVENT_WINDOW_DAYS, None, "8-K item"),
    ):
        if not files_8k:
            out.append(_slot(slot, MISSING, no_stream))
            continue
        lo = (t - pd.Timedelta(days=window)).date()
        sel = ev[(pd.to_datetime(ev["event_time"]).dt.date > lo)]
        if items is not None:
            sel = sel[sel["item_code"].isin(items)]
        if len(sel):
            last = sel.sort_values(["known_at", "event_time"]).iloc[-1]
            out.append(
                _slot(
                    slot,
                    FILLED,
                    f"{len(sel)} {what} row(s); latest {last['item_code']} on {last['event_time']}",
                    source="sec",
                    url=last["source_url"],
                    known_at=last["known_at"],
                    retrieved_at=u["sec_retrieved_at"],
                )
            )
        else:
            out.append(
                _slot(
                    slot,
                    KNOWN_NONE,
                    f"no {what} filed in {window} days",
                    source="sec",
                    retrieved_at=u["sec_retrieved_at"],
                )
            )

    # hierarchy
    kind = u["parent_link_kind"]
    hk = u["hierarchy_known_at"]
    if kind == "relationship" and pd.notna(hk) and hk <= t:
        parent = index["universe"].get(u["ultimate_parent_entity_id"]) or {}
        out.append(
            _slot(
                "hierarchy",
                FILLED,
                f"ultimate parent: {parent.get('name', u['ultimate_parent_lei'])}",
                source="gleif",
                url=f"https://search.gleif.org/#/record/{u['lei']}",
                known_at=hk,
                registration_status=u["hierarchy_registration_status"],
            )
        )
    elif kind == "relationship":
        out.append(
            _slot("hierarchy", MISSING, "parent relationship recorded after the as-of instant")
        )
    elif kind == "exception":
        out.append(
            _slot(
                "hierarchy",
                KNOWN_NONE,
                "GLEIF reporting exception: no parent reported",
                source="gleif",
                url=f"https://search.gleif.org/#/record/{u['lei']}",
                registration_status=u["gleif_registration_status"],
            )
        )
    elif kind == "relationship_not_fetched":
        out.append(_slot("hierarchy", MISSING, "GLEIF reports a parent; relationship not fetched"))
    elif kind == "no_lei":
        out.append(_slot("hierarchy", MISSING, "no LEI, so no GLEIF hierarchy"))
    else:
        out.append(_slot("hierarchy", MISSING, "LEI record carries no Level 2 data"))
    return out


def _slot(slot: str, status: str, detail: str, **kw: Any) -> dict[str, Any]:
    return {
        "slot": slot,
        "status": status,
        "detail": detail,
        "source": kw.get("source"),
        "source_url": kw.get("url"),
        "known_at": kw.get("known_at"),
        "retrieved_at": kw.get("retrieved_at"),
        "period_end": kw.get("period_end"),
        "registration_status": kw.get("registration_status"),
        "form": kw.get("form"),
    }


def build_index(pf: PublicFacts) -> dict[str, Any]:
    return {
        "universe": {r["entity_id"]: r for r in pf.universe.to_dict("records")},
        "events": {k: g for k, g in pf.events.groupby("entity_id")},
        "facts": {k: g for k, g in pf.facts.groupby("entity_id")},
        "filings": {k: g for k, g in pf.filings.groupby("entity_id")},
    }


def slot_table(entity_ids: list[str], pf: PublicFacts) -> pd.DataFrame:
    index = build_index(pf)
    rows = []
    for eid in sorted(set(entity_ids)):
        for s in entity_slots(eid, pf, index):
            rows.append({"entity_id": eid, **s})
    return pd.DataFrame(rows)
