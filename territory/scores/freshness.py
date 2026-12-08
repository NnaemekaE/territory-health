"""Freshness: for each covered slot, is the newest fact within its source's expected cadence?

- identity, SEC: snapshot retrieved no more than 30 days before the as-of instant
  (ASSUMPTION).
- identity, GLEIF: LEI registration ISSUED and next renewal after the as-of instant.
- identity, Wikidata: never fresh; no stated cadence.
- annual_financials, SEC: the newest fiscal year on file is the latest one whose 10-K
  deadline has passed: 60, 75, or 90 days after fiscal year end by filer status (SEC Form
  10-K, General Instruction A).
- leadership_12m and event_90d, SEC: 8-K snapshot retrieved no more than 7 days before the
  as-of instant (ASSUMPTION; 8-K items are due within 4 business days).
- hierarchy, GLEIF: relationship record PUBLISHED (not LAPSED), or LEI ISSUED for a
  reporting exception.

Freshness score = fresh slots / covered slots. It is None when no slot is covered. The age
of the newest fact (days) is kept next to each verdict.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from territory.config import (
    EVENT_SNAPSHOT_MAX_AGE_DAYS,
    IDENTITY_SNAPSHOT_MAX_AGE_DAYS,
    TENK_DEADLINE_DAYS,
)
from territory.scores.slots import FILLED, KNOWN_NONE

FYE_TOLERANCE_DAYS = 14  # 52/53-week fiscal years end on different dates each year


def expected_latest_fye(
    fye_mmdd: str | None, filer_status: str | None, as_of: pd.Timestamp
) -> dt.date | None:
    """The latest fiscal year end whose 10-K deadline has passed by `as_of`."""
    if not fye_mmdd or len(fye_mmdd) != 4 or not fye_mmdd.isdigit():
        return None
    month, day = int(fye_mmdd[:2]), int(fye_mmdd[2:])
    deadline = TENK_DEADLINE_DAYS.get(filer_status or "other", TENK_DEADLINE_DAYS["other"])
    today = as_of.date()
    for year in range(today.year, today.year - 3, -1):
        try:
            fye = dt.date(year, month, min(day, 28) if month == 2 else day)
        except ValueError:
            continue
        if fye + dt.timedelta(days=deadline) <= today:
            return fye
    return None


def snapshot_age_days(retrieved_at, as_of: pd.Timestamp) -> float | None:
    if retrieved_at is None or pd.isna(retrieved_at):
        return None
    return max(0.0, (as_of - pd.Timestamp(retrieved_at)).total_seconds() / 86400)


def slot_freshness(
    row: dict, entity: dict, as_of: pd.Timestamp
) -> tuple[bool | None, float | None, str]:
    """(fresh, age_days, rule) for one slot record. fresh is None for an uncovered slot."""
    if row["status"] not in (FILLED, KNOWN_NONE):
        return None, None, "not covered"
    slot, src = row["slot"], row["source"]
    age = None
    if row.get("known_at") is not None and pd.notna(row.get("known_at")):
        age = (as_of - pd.Timestamp(row["known_at"])).total_seconds() / 86400
    if slot == "identity":
        if src == "sec":
            a = snapshot_age_days(row.get("retrieved_at"), as_of)
            ok = a is not None and a <= IDENTITY_SNAPSHOT_MAX_AGE_DAYS
            return ok, a, f"SEC snapshot within {IDENTITY_SNAPSHOT_MAX_AGE_DAYS} days"
        if src == "gleif":
            nxt = entity.get("gleif_next_renewal")
            ok = entity.get("gleif_registration_status") == "ISSUED" and (
                nxt is not None and pd.notna(nxt) and pd.Timestamp(nxt) > as_of
            )
            return ok, age, "LEI issued and not past renewal"
        return False, age, "no stated cadence (Wikidata)"
    if slot == "annual_financials":
        exp = expected_latest_fye(entity.get("fiscal_year_end"), entity.get("filer_status"), as_of)
        pe = row.get("period_end")
        if pe is None or pd.isna(pe):
            return False, age, "period end unknown"
        pe = pd.Timestamp(pe).date()
        if exp is None:
            ok = (as_of.date() - pe).days <= 365 + TENK_DEADLINE_DAYS["other"]
            return ok, age, "within 455 days of period end (fiscal year end unknown)"
        ok = pe >= exp - dt.timedelta(days=FYE_TOLERANCE_DAYS)
        return ok, age, f"covers fiscal year ending {exp} (10-K deadline passed)"
    if slot in ("leadership_12m", "event_90d"):
        a = snapshot_age_days(row.get("retrieved_at"), as_of)
        ok = a is not None and a <= EVENT_SNAPSHOT_MAX_AGE_DAYS
        return (
            ok,
            age if age is not None else a,
            f"8-K snapshot within {EVENT_SNAPSHOT_MAX_AGE_DAYS} days",
        )
    if slot == "hierarchy":
        status = row.get("registration_status")
        if row["status"] == FILLED:
            return status == "PUBLISHED", age, "relationship record PUBLISHED"
        return status == "ISSUED", age, "LEI issued (reporting exception)"
    return None, age, "unknown slot"


def add_freshness(slots: pd.DataFrame, uni: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    ents = {r["entity_id"]: r for r in uni.to_dict("records")}
    fresh, ages, rules = [], [], []
    for r in slots.to_dict("records"):
        f, a, rule = slot_freshness(r, ents.get(r["entity_id"], {}), as_of)
        fresh.append(f)
        ages.append(a)
        rules.append(rule)
    return slots.assign(fresh=fresh, age_days=ages, freshness_rule=rules)


def freshness(slots_with_fresh: pd.DataFrame) -> pd.Series:
    covered = slots_with_fresh[slots_with_fresh["fresh"].notna()]
    num = covered["fresh"].astype(bool).groupby(covered["entity_id"]).sum()
    den = covered.groupby("entity_id").size()
    out = (num / den).reindex(slots_with_fresh["entity_id"].unique())
    return out
