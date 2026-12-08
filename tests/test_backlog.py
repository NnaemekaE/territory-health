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
    assert bl.iloc[2]["gap"] == "stale" and bl.iloc[2]["reason"].startswith("stale: ")
    assert bl["is_synthetic"].all()
    tg = top_gaps(bl, 2)
    assert len(tg) == 2 and tg.iloc[0]["priority_total"] == 5
