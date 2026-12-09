"""Freshness: for each covered slot, is the newest fact within its source's expected cadence?

- identity, SEC: snapshot retrieved no more than 30 days before the as-of instant
  (ASSUMPTION). This is snapshot recency, not the age of a fact.
- identity, GLEIF: LEI registration ISSUED and next renewal after the as-of instant.
- identity, Wikidata: never fresh; no stated cadence.
- annual_financials, SEC: the newest fiscal year on file is the latest one whose filing
  deadline has passed. 10-K: 60, 75, or 90 days after fiscal year end by filer status (Form
  10-K, General Instruction A). 20-F: four months (Form 20-F, General Instruction A(b)).
- leadership_12m and event_90d, SEC: 8-K snapshot retrieved no more than 7 days before the
  as-of instant (ASSUMPTION; 8-K items are due within 4 business days). Snapshot recency
  again: in a run whose snapshots were taken after the as-of instant, this cannot fail.
- hierarchy, GLEIF: relationship record PUBLISHED (not LAPSED), or LEI ISSUED for a
  reporting exception.

Each verdict carries the rule it was judged by and, when stale, the failing condition in
plain words ("LEI LAPSED", not the rule's passing condition). Freshness score = fresh slots /
covered slots. It is None when no slot is covered.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from territory.config import (
    EVENT_SNAPSHOT_MAX_AGE_DAYS,
    IDENTITY_SNAPSHOT_MAX_AGE_DAYS,
    TENK_DEADLINE_DAYS,
    TWENTYF_DEADLINE_DAYS,
)
from territory.scores.slots import FILLED, KNOWN_NONE

FYE_TOLERANCE_DAYS = 14  # 52/53-week fiscal years end on different dates each year
SNAPSHOT_RULE = "snapshot recency"


def deadline_days(filer_status: str | None, form: str | None) -> int:
    if isinstance(form, str) and form.startswith("20-F"):
        return TWENTYF_DEADLINE_DAYS
    return TENK_DEADLINE_DAYS.get(filer_status or "other", TENK_DEADLINE_DAYS["other"])


def expected_latest_fye(
    fye_mmdd: str | None, filer_status: str | None, as_of: pd.Timestamp, form: str | None = None
) -> dt.date | None:
    """The latest fiscal year end whose annual-report deadline has passed by `as_of`."""
    if not fye_mmdd or len(fye_mmdd) != 4 or not fye_mmdd.isdigit():
        return None
    month, day = int(fye_mmdd[:2]), int(fye_mmdd[2:])
    deadline = deadline_days(filer_status, form)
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
    """Days between the snapshot and the as-of instant; 0 for a snapshot taken after it."""
    if retrieved_at is None or pd.isna(retrieved_at):
        return None
    return max(0.0, (as_of - pd.Timestamp(retrieved_at)).total_seconds() / 86400)


def slot_freshness(
    row: dict, entity: dict, as_of: pd.Timestamp
) -> tuple[bool | None, float | None, str, str]:
    """(fresh, age_days, rule, stale_reason) for one slot record. fresh is None for an
    uncovered slot; stale_reason is "" unless fresh is False."""
    if row["status"] not in (FILLED, KNOWN_NONE):
        return None, None, "not covered", ""
    slot, src = row["slot"], row["source"]
    age = None
    if row.get("known_at") is not None and pd.notna(row.get("known_at")):
        age = (as_of - pd.Timestamp(row["known_at"])).total_seconds() / 86400
    if slot == "identity":
        if src == "sec":
            a = snapshot_age_days(row.get("retrieved_at"), as_of)
            ok = a is not None and a <= IDENTITY_SNAPSHOT_MAX_AGE_DAYS
            rule = f"SEC snapshot within {IDENTITY_SNAPSHOT_MAX_AGE_DAYS} days ({SNAPSHOT_RULE})"
            why = "" if ok else f"SEC snapshot older than {IDENTITY_SNAPSHOT_MAX_AGE_DAYS} days"
            return ok, a, rule, why
        if src == "gleif":
            status = entity.get("gleif_registration_status")
            nxt = entity.get("gleif_next_renewal")
            due = nxt is not None and pd.notna(nxt) and pd.Timestamp(nxt) > as_of
            ok = status == "ISSUED" and due
            why = "" if ok else (f"LEI {status}" if status != "ISSUED" else "LEI past renewal date")
            return ok, age, "LEI issued and not past renewal", why
        return False, age, "no stated cadence (Wikidata)", "Wikidata only: no stated cadence"
    if slot == "annual_financials":
        form = row.get("form")
        exp = expected_latest_fye(
            entity.get("fiscal_year_end"), entity.get("filer_status"), as_of, form
        )
        pe = row.get("period_end")
        if pe is None or pd.isna(pe):
            return False, age, "period end unknown", "period end unknown"
        pe = pd.Timestamp(pe).date()
        if exp is None:
            ok = (as_of.date() - pe).days <= 365 + TENK_DEADLINE_DAYS["other"]
            why = "" if ok else f"newest fiscal year on file ends {pe}"
            return ok, age, "within 455 days of period end (fiscal year end unknown)", why
        ok = pe >= exp - dt.timedelta(days=FYE_TOLERANCE_DAYS)
        what = "20-F" if isinstance(form, str) and form.startswith("20-F") else "10-K"
        why = "" if ok else f"newest fiscal year on file ends {pe}; {exp} was due"
        return ok, age, f"covers fiscal year ending {exp} ({what} deadline passed)", why
    if slot in ("leadership_12m", "event_90d"):
        a = snapshot_age_days(row.get("retrieved_at"), as_of)
        ok = a is not None and a <= EVENT_SNAPSHOT_MAX_AGE_DAYS
        rule = f"8-K snapshot within {EVENT_SNAPSHOT_MAX_AGE_DAYS} days ({SNAPSHOT_RULE})"
        why = "" if ok else f"8-K snapshot older than {EVENT_SNAPSHOT_MAX_AGE_DAYS} days"
        return ok, age if age is not None else a, rule, why
    if slot == "hierarchy":
        status = row.get("registration_status")
        if row["status"] == FILLED:
            ok = status == "PUBLISHED"
            return ok, age, "relationship record PUBLISHED", "" if ok else f"relationship {status}"
        ok = status == "ISSUED"
        why = "" if ok else f"LEI {status} (reporting-exception record)"
        return ok, age, "LEI issued (reporting exception)", why
    return None, age, "unknown slot", ""


def add_freshness(slots: pd.DataFrame, uni: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    ents = {r["entity_id"]: r for r in uni.to_dict("records")}
    fresh, ages, rules, whys = [], [], [], []
    for r in slots.to_dict("records"):
        f, a, rule, why = slot_freshness(r, ents.get(r["entity_id"], {}), as_of)
        fresh.append(f)
        ages.append(a)
        rules.append(rule)
        whys.append(why)
    return slots.assign(fresh=fresh, age_days=ages, freshness_rule=rules, stale_reason=whys)


def freshness(slots_with_fresh: pd.DataFrame) -> pd.Series:
    covered = slots_with_fresh[slots_with_fresh["fresh"].notna()]
    num = covered["fresh"].astype(bool).groupby(covered["entity_id"]).sum()
    den = covered.groupby("entity_id").size()
    out = (num / den).reindex(slots_with_fresh["entity_id"].unique())
    return out
