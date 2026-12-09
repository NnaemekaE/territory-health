"""The territory summary counts rows and buying entities apart, and never counts an SEC filer
outside the fetched pool as having no financials."""

import pandas as pd

from territory.evaluate.evaluate import territory_summary


def _rows() -> pd.DataFrame:
    # Two rows of buyer A (one a subsidiary), one row of B, one of C, one unresolved row.
    return pd.DataFrame(
        {
            "row_id": ["R1", "R2", "R3", "R4", "R5"],
            "split": ["train", "train", "development", "development", "train"],
            "badge": ["High", "Medium", "High", "Medium", "No public match"],
            "linked_entity_id": ["a", "a_sub", "b", "c", None],
            "buying_entity_id": ["a", "a", "b", "c", None],
            "true_buying_entity_id": ["a", "a", "b", "c", ""],
            "is_rolled_up": [False, True, False, False, False],
        }
    )


def test_counts_rows_and_buyers_apart():
    t = territory_summary(_rows(), annual_missing={"b", "a_sub"}, not_fetched=frozenset({"c"}))
    assert t["rows"] == 5
    assert t["resolved_rows"] == 4 and t["unresolved_rows"] == 1
    assert t["resolved_buying_entities"] == 3
    assert t["distinct_buying_entities"] == 4
    assert t["true_distinct_buying_entities"] == 4
    assert t["rows_flagged_by_rollup"] == 1
    assert t["rows_adding_no_new_buying_entity"] == 1
    assert t["buying_entities_with_several_rows"] == 1
    assert t["badges"] == {
        "High": 2,
        "Medium": 2,
        "Verify before quoting": 0,
        "No public match": 1,
    }
    # Buyer A has a subsidiary with no financials, but A itself is not missing.
    assert t["buying_entities_without_annual_financials"] == 1
    assert t["resolved_rows_without_annual_financials"] == 2
    # C files with the SEC outside the fetched pool: reported apart, not as missing.
    assert t["buying_entities_sec_not_fetched"] == 1
