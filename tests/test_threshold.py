"""Merge threshold: break-even unless the training rows prove a move pays; cautious ties."""

from __future__ import annotations

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from territory.evaluate.metrics import wilson
from territory.resolve.threshold import (
    choose_threshold,
    cost_curve,
    empirical_minimum,
    outcomes,
)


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
    # One right and one wrong row below 5/6 prove nothing, so break-even holds.
    assert choice.threshold == choice.theoretical == round(5 / 6, 6)
    assert choice.false_merges == 0


row = st.tuples(
    st.sampled_from(["a", "b", "c", None]),
    st.floats(min_value=0, max_value=1, allow_nan=False),
    st.sampled_from(["a", "b", "c", ""]),
)


@settings(max_examples=60, deadline=None)
@given(st.lists(row, min_size=1, max_size=25), st.floats(min_value=0.5, max_value=20))
def test_choice_is_the_minimum_among_allowed_thresholds(rows, ratio) -> None:
    links = pd.DataFrame(rows, columns=["pred_entity_id", "probability", "true_entity_id"])
    links.loc[links["pred_entity_id"].isna(), "probability"] = None
    curve = cost_curve(links, ratio, 1.0)
    choice = choose_threshold(links, ratio, 1.0)
    # Break-even itself always passes the evidence test.
    assert bool(curve.loc[curve["threshold"] == choice.theoretical, "allowed"].all())
    curve = curve[curve["allowed"]]
    assert choice.cost == curve["cost"].min()
    # Every allowed move off break-even is backed by the band's Wilson interval.
    for r in curve.to_dict("records"):
        if r["band_n"] and r["threshold"] != choice.theoretical:
            lo, hi = wilson(r["band_correct"], r["band_n"])
            assert (
                lo >= choice.theoretical
                if r["threshold"] < choice.theoretical
                else (hi < choice.theoretical)
            )
    ordered = curve.sort_values("threshold")
    assert ordered["false_merges"].is_monotonic_decreasing
    assert ordered["missed_matches"].is_monotonic_increasing
    ties = curve[curve["cost"] == choice.cost]
    gaps = (ties["threshold"] - choice.theoretical).abs()
    assert abs(choice.threshold - choice.theoretical) == gaps.min()
    assert choice.threshold == ties[gaps == gaps.min()]["threshold"].max()


def test_no_reason_to_move_means_break_even() -> None:
    # Every candidate far from the break-even point is right or clearly wrong, so the whole
    # stretch around 5/6 costs the same and the threshold is the break-even point itself.
    links = pd.DataFrame(
        {
            "pred_entity_id": ["a", "b", "c"],
            "probability": [0.99, 0.97, 0.10],
            "true_entity_id": ["a", "b", ""],
        }
    )
    choice = choose_threshold(links, 5.0, 1.0)
    assert choice.cost == 0
    assert choice.threshold == round(5 / 6, 6)


def test_a_few_right_links_do_not_move_the_threshold() -> None:
    # One right link at 0.40 and no wrong link above 0.10: the bare cost minimum drops to
    # 0.40, at every cost ratio. One row cannot prove the band is above 5/6, so the evidence
    # test keeps break-even.
    links = pd.DataFrame(
        {
            "pred_entity_id": ["a", "b", "c"],
            "probability": [0.99, 0.40, 0.10],
            "true_entity_id": ["a", "b", ""],
        }
    )
    assert empirical_minimum(links, 5.0, 1.0).threshold == 0.40
    assert empirical_minimum(links, 20.0, 1.0).threshold == 0.40  # the ratio did not matter
    choice = choose_threshold(links, 5.0, 1.0)
    assert choice.threshold == round(5 / 6, 6)
    assert (choice.false_merges, choice.missed_matches) == (0, 1)


def test_enough_right_links_move_the_threshold_down() -> None:
    # 30 right links between 0.60 and 0.80: Wilson lower bound 0.886 >= 5/6, so accepting
    # them is proven worth it and the threshold drops to the top of the flat stretch.
    n = 30
    links = pd.DataFrame(
        {
            "pred_entity_id": ["a"] + [f"r{i}" for i in range(n)] + ["w"],
            "probability": [0.99] + [0.60 + 0.2 * i / n for i in range(n)] + [0.10],
            "true_entity_id": ["a"] + [f"r{i}" for i in range(n)] + [""],
        }
    )
    assert wilson(n, n)[0] >= 5 / 6
    choice = choose_threshold(links, 5.0, 1.0)
    assert choice.threshold == 0.60 and (choice.false_merges, choice.missed_matches) == (0, 0)
    assert (choice.band_n, choice.band_correct) == (n, n)


def test_enough_wrong_links_move_the_threshold_up() -> None:
    # Ten wrong links between 5/6 and 0.90 (Wilson upper bound 0.28 < 5/6): rejecting them
    # is proven worth it.
    links = pd.DataFrame(
        {
            "pred_entity_id": ["a"] + [f"w{i}" for i in range(10)],
            "probability": [0.99] + [0.84 + 0.005 * i for i in range(10)],
            "true_entity_id": ["a"] + [""] * 10,
        }
    )
    choice = choose_threshold(links, 5.0, 1.0)
    assert choice.threshold > 0.885 and choice.false_merges == 0


def test_a_link_rated_exactly_at_break_even_is_accepted() -> None:
    # A 5-of-6 key path is stored as 0.833333; at 5:1 it sits exactly at break-even.
    links = pd.DataFrame(
        {"pred_entity_id": ["a"], "probability": [round(5 / 6, 6)], "true_entity_id": ["a"]}
    )
    choice = choose_threshold(links, 5.0, 1.0)
    assert outcomes(links, choice.threshold) == (0, 0)
