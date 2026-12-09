"""Wilson intervals, P/R/F1 counting, and calibration."""

from __future__ import annotations

import math

import pandas as pd
from hypothesis import given
from hypothesis import strategies as st

from territory.evaluate.metrics import calibration, prf, wilson


def test_wilson_reference_value() -> None:
    lo, hi = wilson(8, 10)
    assert abs(lo - 0.4902) < 1e-3 and abs(hi - 0.9433) < 1e-3
    assert all(math.isnan(v) for v in wilson(0, 0))


@given(st.integers(min_value=1, max_value=500), st.data())
def test_wilson_contains_the_point_estimate(n: int, data) -> None:
    k = data.draw(st.integers(min_value=0, max_value=n))
    lo, hi = wilson(k, n)
    assert 0.0 <= lo <= k / n + 1e-12 and k / n - 1e-12 <= hi <= 1.0


def test_prf_counts() -> None:
    df = pd.DataFrame(
        {
            "accepted": [True, True, True, False, False],
            "pred_entity_id": ["a", "b", "z", "d", None],
            "true_entity_id": ["a", "b", "c", "d", ""],
        }
    )
    r = prf(df, seed=1, n_boot=200)
    assert (r.n_rows, r.n_matchable, r.accepted, r.correct, r.false_merges) == (5, 4, 3, 2, 1)
    assert abs(r.precision - 2 / 3) < 1e-12 and abs(r.recall - 0.5) < 1e-12
    assert abs(r.f1 - 2 * (2 / 3) * 0.5 / (2 / 3 + 0.5)) < 1e-12
    assert r.f1_ci[0] <= r.f1 <= r.f1_ci[1]
    assert prf(df, seed=1, n_boot=200) == r  # seeded bootstrap is deterministic


def test_calibration_perfect_and_binned() -> None:
    df = pd.DataFrame(
        {
            "probability": [1.0, 1.0, 0.0, 0.0, None],
            "top_correct": [True, True, False, False, False],
        }
    )
    table, brier, ece = calibration(df)
    assert brier == 0.0 and ece == 0.0
    assert int(table["n"].sum()) == 4
    assert table.iloc[-1]["bin"] == "[0.99, 1]"


def test_cluster_bootstrap_resamples_whole_groups() -> None:
    # Four rows of one company, all wrong, and four singletons, all right. Resampling rows
    # treats the four errors as independent; resampling companies does not, so its interval
    # is at least as wide.
    df = pd.DataFrame(
        {
            "accepted": [True] * 8,
            "pred_entity_id": ["x", "x", "x", "x", "a", "b", "c", "d"],
            "true_entity_id": ["y", "y", "y", "y", "a", "b", "c", "d"],
            "buyer": ["y", "y", "y", "y", "a", "b", "c", "d"],
        }
    )
    rows = prf(df, seed=3, n_boot=2000)
    grouped = prf(df, seed=3, n_boot=2000, groups="buyer")
    assert rows.f1 == grouped.f1
    assert grouped.f1_ci[1] - grouped.f1_ci[0] >= rows.f1_ci[1] - rows.f1_ci[0]
    assert grouped.f1_ci[1] == 1.0  # a resample can leave the wrong company out entirely


def test_f1_interval_does_not_collapse_when_every_row_is_right() -> None:
    # 12 rows, all accepted and right: a bootstrap alone gives (1, 1).
    df = pd.DataFrame(
        {
            "accepted": [True] * 12,
            "pred_entity_id": [f"e{i}" for i in range(12)],
            "true_entity_id": [f"e{i}" for i in range(12)],
        }
    )
    r = prf(df, seed=1, n_boot=200)
    assert r.f1 == 1.0 and r.f1_ci[1] == 1.0
    p_lo, r_lo = r.precision_ci[0], r.recall_ci[0]
    assert abs(r.f1_ci[0] - 2 * p_lo * r_lo / (p_lo + r_lo)) < 1e-12
    assert r.f1_ci[0] < 0.9
