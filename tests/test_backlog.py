"""Collect-next backlog: one line per entity and slot, ranked by user priority."""

from __future__ import annotations

import pandas as pd

from territory.backlog import backlog, top_gaps


def test_backlog_groups_rows_and_ranks_by_priority() -> None:
    accounts = pd.DataFrame(
        {
            "row_id": ["001", "002", "003", "004"],
            "account_name": ["Alpha", "Alpha Inc", "Beta", "Mystery Co"],
            "account_priority": [1, 5, 3, 3],
            "linked_entity_id": ["e:a", "e:a", "e:b", None],
            "badge": ["High", "High", "Medium", "No public match"],
        }
    )
    slots = pd.DataFrame(
        [
            {
                "entity_id": "e:a",
                "slot": "hierarchy",
                "status": "missing",
                "detail": "no LEI, so no GLEIF hierarchy",
                "fresh": None,
                "freshness_rule": "",
            },
            {
                "entity_id": "e:a",
                "slot": "identity",
                "status": "filled",
                "detail": "",
                "fresh": True,
                "freshness_rule": "ok",
            },
            {
                "entity_id": "e:b",
                "slot": "annual_financials",
                "status": "filled",
                "detail": "",
                "fresh": False,
                "freshness_rule": "covers fiscal year ending 2025-12-31",
                "stale_reason": "newest fiscal year on file ends 2024-12-31",
            },
        ]
    )
    bl = backlog(accounts, slots)
    assert list(bl["rank"]) == [1, 2, 3]
    first = bl.iloc[0]
    assert first["row_ids"] == "001,002" and first["account_priority"] == 5
    assert first["slot"] == "hierarchy" and first["gap"] == "missing"
    # Priority ties break on slot weight: identity (unresolved row) before financials.
    assert bl.iloc[1]["row_ids"] == "004" and bl.iloc[1]["slot"] == "identity"
    # A stale line names the failing condition, not the rule it failed.
    assert bl.iloc[2]["reason"] == "stale: newest fiscal year on file ends 2024-12-31"
    assert bl["is_synthetic"].all()
    tg = top_gaps(bl, 2)
    assert len(tg) == 2 and tg.iloc[0]["priority_total"] == 5


def test_top_gaps_merge_slots_closed_by_one_action() -> None:
    from territory.scores.slots import NO_8K_NOT_SEC

    accounts = pd.DataFrame(
        {
            "row_id": ["001", "002"],
            "account_name": ["Alpha", "Beta"],
            "account_priority": [2, 3],
            "linked_entity_id": ["e:a", "e:b"],
            "badge": ["High", "High"],
        }
    )
    slots = pd.DataFrame(
        [
            {"entity_id": e, "slot": s, "status": "missing", "detail": NO_8K_NOT_SEC}
            for e in ("e:a", "e:b")
            for s in ("leadership_12m", "event_90d")
        ]
    )
    tg = top_gaps(backlog(accounts, slots), 5)
    assert len(tg) == 1
    row = tg.iloc[0]
    assert row["slots"] == "leadership_12m, event_90d"
    assert (row["accounts"], row["rows"], row["priority_total"]) == (2, 2, 5)
