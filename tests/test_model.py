"""The supervised matcher: labelled pairs, level counts, smoothing, one-match probabilities,
and out-of-fold scores."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from territory.pipeline import fold_of_rows, top_candidates
from territory.resolve.splink_model import (
    closest_variant_pairs,
    one_match_probabilities,
    set_probabilities,
)


def test_closest_variant_pair_is_the_most_similar_name() -> None:
    left = pd.DataFrame({"unique_id": ["R1", "R2"], "name_norm": ["acme widgets", "nothing"]})
    right = pd.DataFrame(
        {
            "unique_id": ["E1#0", "E1#1", "E2#0"],
            "entity_id": ["E1", "E1", "E2"],
            "name_norm": ["acme widget holdings", "acme widgets", "other"],
        }
    )
    pairs = closest_variant_pairs(left, right, {"R1": "E1"})
    # One pair per labelled row; R2 has no true entity, so it gives no match pair.
    assert pairs.to_dict("records") == [{"unique_id_l": "R1", "unique_id_r": "E1#1"}]


def test_closest_variant_tie_goes_to_the_lowest_record_id() -> None:
    left = pd.DataFrame({"unique_id": ["R1"], "name_norm": ["acme"]})
    right = pd.DataFrame(
        {"unique_id": ["E1#1", "E1#0"], "entity_id": ["E1", "E1"], "name_norm": ["acme", "acme"]}
    )
    pairs = closest_variant_pairs(left, right, {"R1": "E1"})
    assert pairs["unique_id_r"].tolist() == ["E1#0"]


def test_smoothing_keeps_every_level_above_zero() -> None:
    model = {
        "comparisons": [
            {
                "comparison_levels": [
                    {"is_null_level": True},
                    {"label_for_charts": "exact"},
                    {"label_for_charts": "else"},
                ]
            }
        ]
    }
    m = [{"levels": [{"count": 10}, {"count": 0}]}]
    u = [{"levels": [{"count": 0}, {"count": 1000}]}]
    set_probabilities(model, m, u, alpha=1.0)
    exact, other = model["comparisons"][0]["comparison_levels"][1:]
    assert exact["m_probability"] == 11 / 12 and other["m_probability"] == 1 / 12
    assert exact["u_probability"] == 1 / 1002 and other["u_probability"] == 1001 / 1002
    assert "m_probability" not in model["comparisons"][0]["comparison_levels"][0]


def _p(w: float) -> float:
    return 2.0**w / (1.0 + 2.0**w)


def test_one_candidate_keeps_its_pairwise_probability() -> None:
    got = one_match_probabilities(pd.Series(["R1"]), pd.Series([3.0]))
    assert math.isclose(got.iloc[0], _p(3.0))


def test_two_strong_candidates_split_the_belief() -> None:
    got = one_match_probabilities(pd.Series(["R1", "R1", "R2"]), pd.Series([40.0, 40.0, 40.0]))
    assert math.isclose(got.iloc[0], 0.5) and math.isclose(got.iloc[1], 0.5)
    assert math.isclose(got.iloc[2], 1.0)


@settings(max_examples=80, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from(["a", "b", "c"]), st.floats(min_value=-60, max_value=200)),
        min_size=1,
        max_size=12,
    )
)
def test_one_match_probabilities_are_a_sub_distribution(rows) -> None:
    groups = pd.Series([g for g, _ in rows])
    w = pd.Series([x for _, x in rows])
    got = one_match_probabilities(groups, w)
    assert np.isfinite(got).all() and (got >= 0).all()
    totals = got.groupby(groups.to_numpy()).sum()
    assert (totals <= 1 + 1e-9).all()
    for g in set(groups):
        idx = groups[groups == g].index
        # Never more than the pairwise probability; the ranking within a row is kept.
        assert (got[idx] <= w[idx].map(_p) + 1e-12).all()
        order_w = w[idx].sort_values(kind="stable").index
        assert got[order_w].is_monotonic_increasing


def test_top_candidates_rank_entities_not_records() -> None:
    pred = pd.DataFrame(
        {
            "unique_id_l": ["R1", "R1", "R1"],
            "unique_id_r": ["E1#0", "E1#1", "E2#0"],
            "match_probability": [_p(10), _p(4), _p(2)],
            "match_weight": [10.0, 4.0, 2.0],
            "match_key": [0, 0, 1],
        }
    )
    right = pd.DataFrame({"unique_id": ["E1#0", "E1#1", "E2#0"], "entity_id": ["E1", "E1", "E2"]})
    c = top_candidates(pred, right)
    assert c["entity_id"].tolist() == ["E1", "E2"]
    assert c["rank"].tolist() == [1, 2]
    # The second record of E1 is not a rival of the first.
    expected = 2.0**10 / (1 + 2.0**10 + 2.0**2)
    # Stored at 6 decimals, so every later choice reads the same number on any platform.
    assert c["link_probability"].iloc[0] == round(expected, 6)


def test_folds_keep_a_buying_entity_together() -> None:
    labels = pd.DataFrame(
        {
            "row_id": [f"R{i}" for i in range(12)],
            "true_buying_entity_id": ["B1", "B1", "B1", "B2", "B2", None, None, "B3", "B4", "B5"]
            + [None, "B3"],
        }
    )
    folds = fold_of_rows(list(labels["row_id"]), labels, k=5, seed=7)
    assert set(folds) == set(labels["row_id"])
    assert len({folds["R0"], folds["R1"], folds["R2"]}) == 1
    assert folds["R3"] == folds["R4"] and folds["R7"] == folds["R11"]
    assert set(folds.values()) <= set(range(5))
    assert folds == fold_of_rows(list(labels["row_id"]), labels, k=5, seed=7)


def test_out_of_fold_never_scores_a_row_with_a_model_that_saw_it(monkeypatch) -> None:
    import territory.pipeline as pl

    rows = pd.DataFrame({"row_id": [f"R{i}" for i in range(20)]})
    labels = pd.DataFrame(
        {
            "row_id": rows["row_id"],
            "true_entity_id": [f"E{i % 7}" for i in range(20)],
            "true_buying_entity_id": [f"B{i % 7}" for i in range(20)],
        }
    )
    scored: list[str] = []

    def fake_fit(fit_rows, right, truth):
        return {"rows": set(fit_rows["row_id"])}

    def fake_predict(held_rows, right, model):
        assert not set(held_rows["row_id"]) & model["rows"]
        assert len(model["rows"]) + len(held_rows) == len(rows)
        scored.extend(held_rows["row_id"])
        return pd.DataFrame()

    monkeypatch.setattr(pl, "fit_model", fake_fit)
    monkeypatch.setattr(pl, "predict", fake_predict)
    empty = pd.DataFrame(columns=pl.CANDIDATE_COLUMNS)
    monkeypatch.setattr(pl, "top_candidates", lambda *a, **k: empty)
    out = pl.out_of_fold(rows, pd.DataFrame(), labels)
    assert sorted(scored) == sorted(rows["row_id"])
    assert out["row_id"].tolist() == scored and out["oof_pred_entity_id"].isna().all()
