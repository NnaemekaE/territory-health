"""Freshness rules: 10-K deadlines by filer status, snapshot ages, hierarchy status."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from territory.scores.freshness import add_freshness, expected_latest_fye, freshness, slot_freshness

AS_OF = pd.Timestamp("2026-12-08T00:00:00Z")


@pytest.mark.parametrize(
    ("fye", "status", "expected"),
    [
        ("1231", "large_accelerated", dt.date(2025, 12, 31)),  # FY2026 not yet due
        ("0930", "large_accelerated", dt.date(2026, 9, 30)),  # due 2026-11-29
        ("0930", "accelerated", dt.date(2025, 9, 30)),  # due 2026-12-14
        ("0930", "other", dt.date(2025, 9, 30)),  # due 2026-12-29
        ("0831", "other", dt.date(2026, 8, 31)),  # due 2026-11-29
        ("0229", "other", dt.date(2026, 2, 28)),
        ("1231", None, dt.date(2025, 12, 31)),
        ("", "other", None),
        ("13x1", "other", None),
    ],
)
def test_expected_latest_fye(fye, status, expected) -> None:
    assert expected_latest_fye(fye, status, AS_OF) == expected


def _row(**kw) -> dict:
    base = {
        "entity_id": "e",
        "slot": "annual_financials",
        "source": "sec",
        "status": "filled",
        "known_at": None,
        "retrieved_at": None,
        "period_end": None,
        "registration_status": None,
        "form": None,
    }
    base.update(kw)
    return base


def test_annual_financials_fresh_only_for_latest_due_year() -> None:
    ent = {"fiscal_year_end": "1231", "filer_status": "large_accelerated"}
    ok, _, rule, why = slot_freshness(_row(period_end="2025-12-31"), ent, AS_OF)
    assert ok is True and "2025-12-31" in rule and why == ""
    stale, _, _, why = slot_freshness(_row(period_end="2024-12-31"), ent, AS_OF)
    assert stale is False
    assert why == "newest fiscal year on file ends 2024-12-31; 2025-12-31 was due"


def test_twenty_f_filers_get_four_months() -> None:
    # Fiscal year ending 2026-08-31: a 10-K "other" filer was due 2026-11-29; a 20-F filer
    # is due four months later (about 2026-12-29), so FY2025 is still the latest due year.
    assert expected_latest_fye("0831", "other", AS_OF) == dt.date(2026, 8, 31)
    assert expected_latest_fye("0831", None, AS_OF, form="20-F") == dt.date(2025, 8, 31)
    ent = {"fiscal_year_end": "0831", "filer_status": None}
    ok, _, rule, _ = slot_freshness(_row(period_end="2025-08-31", form="20-F"), ent, AS_OF)
    assert ok is True and "20-F" in rule


def test_uncovered_slot_has_no_verdict() -> None:
    assert slot_freshness(_row(status="missing"), {}, AS_OF)[0] is None


def test_event_snapshot_age_rule() -> None:
    fresh = _row(slot="event_90d", status="known_none", retrieved_at=AS_OF - pd.Timedelta(days=3))
    old = _row(slot="event_90d", status="known_none", retrieved_at=AS_OF - pd.Timedelta(days=30))
    assert slot_freshness(fresh, {}, AS_OF)[0] is True
    assert slot_freshness(old, {}, AS_OF)[0] is False


def test_hierarchy_rules() -> None:
    pub = _row(slot="hierarchy", source="gleif", registration_status="PUBLISHED")
    lapsed = _row(slot="hierarchy", source="gleif", registration_status="LAPSED")
    exc = _row(slot="hierarchy", source="gleif", status="known_none", registration_status="ISSUED")
    exc_lapsed = _row(
        slot="hierarchy", source="gleif", status="known_none", registration_status="LAPSED"
    )
    assert slot_freshness(pub, {}, AS_OF)[0] is True
    assert slot_freshness(lapsed, {}, AS_OF)[0] is False
    assert slot_freshness(exc, {}, AS_OF)[0] is True
    # The stale reason names the failing condition, not the rule's passing one.
    assert slot_freshness(lapsed, {}, AS_OF)[3] == "relationship LAPSED"
    assert slot_freshness(exc_lapsed, {}, AS_OF)[3] == "LEI LAPSED (reporting-exception record)"


def test_gleif_identity_stale_reason() -> None:
    row = _row(slot="identity", source="gleif")
    retired = {"gleif_registration_status": "RETIRED", "gleif_next_renewal": None}
    due = {"gleif_registration_status": "ISSUED", "gleif_next_renewal": "2026-01-01T00:00Z"}
    assert slot_freshness(row, retired, AS_OF)[3] == "LEI RETIRED"
    assert slot_freshness(row, due, AS_OF)[3] == "LEI past renewal date"


def test_freshness_is_share_of_covered_slots() -> None:
    slots = pd.DataFrame(
        [
            _row(slot="hierarchy", source="gleif", registration_status="PUBLISHED"),
            _row(slot="hierarchy", source="gleif", registration_status="LAPSED"),
            _row(slot="identity", status="missing"),
        ]
    )
    uni = pd.DataFrame({"entity_id": ["e"]})
    f = freshness(add_freshness(slots, uni, AS_OF))
    assert f["e"] == 0.5
