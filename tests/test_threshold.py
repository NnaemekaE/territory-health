"""Merge threshold: minimum expected cost, cautious ties, monotone error counts."""

from __future__ import annotations

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from territory.resolve.threshold import choose_threshold, cost_curve, outcomes


def _links() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pred_entity_id": ["a", "b", "c", "d", None],
            "probability": [0.99, 0.95, 0.60, 0.40, None],
            "true_entity_id": ["a", "b", "x", "d", ""],
        }
    )


def test_outcomes_count_false_merges_and_misses() -> None:
    links = _links()
    assert outcomes(links, 0.0) == (1, 1)  # c is a false merge; x was missed
    assert outcomes(links, 0.9) == (0, 2)  # c and d missed
    assert outcomes(links, 1.5) == (0, 4)


def test_choose_threshold_example() -> None:
    choice = choose_threshold(_links(), c_fm=5.0, c_mm=1.0)
    # Accepting c (p=0.60) costs 5; leaving d (p=0.40) out costs 1, so the cut sits above 0.60.
    assert choice.threshold > 0.60
    assert choice.false_merges == 0
    assert abs(choice.theoretical - 5 / 6) < 1e-12


row = st.tuples(
    st.sampled_from(["a", "b", "c", None]),
    st.floats(min_value=0, max_value=1, allow_nan=False),
    st.sampled_from(["a", "b", "c", ""]),
)


@settings(max_examples=60, deadline=None)
@given(st.lists(row, min_size=1, max_size=25), st.floats(min_value=0.5, max_value=20))
def test_choice_is_the_curve_minimum(rows, ratio) -> None:
    links = pd.DataFrame(rows, columns=["pred_entity_id", "probability", "true_entity_id"])
    links.loc[links["pred_entity_id"].isna(), "probability"] = None
    curve = cost_curve(links, ratio, 1.0)
    choice = choose_threshold(links, ratio, 1.0)
    assert choice.cost == curve["cost"].min()
    ordered = curve.sort_values("threshold")
    assert ordered["false_merges"].is_monotonic_decreasing
    assert ordered["missed_matches"].is_monotonic_increasing
    ties = curve[curve["cost"] == choice.cost]
    assert choice.threshold == ties["threshold"].max()
