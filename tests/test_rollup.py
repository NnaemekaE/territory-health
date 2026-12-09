"""Roll-up to buying entities keeps every row and follows the GLEIF ultimate parent."""

from __future__ import annotations

import pandas as pd

from territory.resolve.rollup import buying_entity_of, rollup, true_distinct_buying_entities


def test_buying_entity_follows_chain_and_stops_on_loops() -> None:
    parent = {"c": "b", "b": "a", "a": None, "x": "y", "y": "x"}
    assert buying_entity_of("c", parent) == "a"
    assert buying_entity_of("a", parent) == "a"
    assert buying_entity_of("x", parent) in {"x", "y"}
    assert buying_entity_of(None, parent) is None


def test_rollup_preserves_rows_and_counts() -> None:
    uni = pd.DataFrame(
        {
            "entity_id": ["p", "s1", "s2", "q"],
            "name": ["Parent Co", "Sub One", "Sub Two", "Solo Inc"],
            "ultimate_parent_entity_id": [None, "p", "p", None],
        }
    )
    acc = pd.DataFrame(
        {
            "row_id": ["001", "002", "003", "004", "005", "006"],
            "account_name": ["Parent", "Sub One", "Sub Two", "Solo", "Solo Inc", "Unknown"],
            "linked_entity_id": ["p", "s1", "s2", "q", "q", None],
        }
    )
    out, summary = rollup(acc, uni)
    assert len(out) == 6 and list(out["row_id"]) == list(acc["row_id"])
    by = out.set_index("row_id")
    assert set(by.loc[["001", "002", "003"], "buying_entity_id"]) == {"p"}
    assert "subsidiary of Parent Co" in by.loc["002", "rollup_reason"]
    assert by.loc["005", "rollup_reason"] == "same buying entity as 004"
    assert by.loc["004", "rollup_reason"] == "self" and not by.loc["004", "is_rolled_up"]
    assert by.loc["006", "buying_group_size"] == 1
    assert summary.rows == 6 and summary.resolved_rows == 5 and summary.unresolved_rows == 1
    assert summary.resolved_buying_entities == 2
    assert summary.distinct_buying_entities == 3
    assert summary.rows_rolled_into_another == 3


def test_true_distinct_counts_no_match_rows_individually() -> None:
    labels = pd.DataFrame({"true_buying_entity_id": ["p", "p", "q", "", ""]})
    assert true_distinct_buying_entities(labels) == 4


def test_rollup_ignores_a_parent_published_after_the_as_of_instant() -> None:
    as_of = pd.Timestamp("2026-12-08T00:00:00Z")
    uni = pd.DataFrame(
        {
            "entity_id": ["p", "s", "late"],
            "name": ["Parent Co", "Sub Co", "Late Sub"],
            "ultimate_parent_entity_id": [None, "p", "p"],
            "hierarchy_known_at": [
                pd.NaT,
                pd.Timestamp("2020-01-01T00:00:00Z"),
                pd.Timestamp("2026-12-08T16:00:00Z"),
            ],
        }
    )
    acc = pd.DataFrame(
        {"row_id": ["1", "2"], "account_name": ["Sub", "Late"], "linked_entity_id": ["s", "late"]}
    )
    out, _ = rollup(acc, uni, as_of)
    by = out.set_index("row_id")
    assert by.loc["1", "buying_entity_id"] == "p"
    assert by.loc["2", "buying_entity_id"] == "late"  # not public by the as-of instant
