"""Choose the merge threshold (ADR 001): break-even unless the training rows prove otherwise.

A row's top candidate is accepted when its link probability is at or above the threshold.
- False merge: an accepted link to the wrong entity, or a link for a row with no true match.
- Missed match: a row with a true match in the universe that ends without the correct link.
Expected cost = C_false_merge x false merges + C_missed_match x missed matches.

For calibrated probabilities, accepting a link is worth it when p >= r / (1 + r), where r is
the cost ratio: the break-even threshold. The cost ratio sets it, so the ratio always binds.

The training rows' out-of-fold scores may move the threshold away from break-even, but only
as far as they prove it pays off. Moving down to t accepts the band of rows with
t <= p < break-even; that is allowed only when the 95% Wilson lower bound of the band's
precision is at or above break-even. Moving up to t rejects the band break-even <= p < t;
that is allowed only when the band's 95% Wilson upper bound is below break-even. Among the
allowed thresholds the lowest expected cost wins; ties go to the one closest to break-even,
then to the higher one.

Why the evidence test: a training split with few rows that have no true match shows almost
no wrong links at any score, so a bare cost minimum would drop the threshold to the lowest
correct link at every cost ratio. That says little about the cost of a false merge and makes
the ratio irrelevant. `empirical_minimum` keeps that bare rule for comparison only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from territory.evaluate.metrics import wilson


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    cost: float
    false_merges: int
    missed_matches: int
    ratio: float
    theoretical: float
    # Training rows between the chosen threshold and break-even, and how many were right.
    band_n: int = 0
    band_correct: int = 0


def outcomes(links: pd.DataFrame, tau: float) -> tuple[int, int]:
    """links: one row per messy row with pred_entity_id (or None), probability, true_entity_id
    (empty string when the row has no true match)."""
    has_pred = links["pred_entity_id"].notna() & (links["pred_entity_id"] != "")
    accepted = has_pred & (links["probability"] >= tau)
    has_truth = links["true_entity_id"] != ""
    correct = accepted & (links["pred_entity_id"] == links["true_entity_id"])
    false_merges = int((accepted & ~correct).sum())
    missed = int((has_truth & ~correct).sum())
    return false_merges, missed


PROB_DECIMALS = 6  # link probabilities are stored at this precision (territory.pipeline)


def break_even(c_fm: float, c_mm: float) -> float:
    """r / (1 + r), at the precision link probabilities carry, so a link rated exactly at the
    break-even point (a 5 of 6 key path at 5:1) is accepted, as p >= r / (1 + r) says."""
    r = c_fm / c_mm
    return round(r / (1.0 + r), PROB_DECIMALS)


def candidate_thresholds(probs: pd.Series, extra: tuple[float, ...] = ()) -> list[float]:
    """0 (accept all), every observed probability v and the next float above it, any extra
    points, and a value just above 1 (accept nothing).

    The cost is constant for thresholds in (v_k, v_k+1], so v_k+1 is the upper end of a flat
    stretch and the next float above v_k is its lower end."""
    vals = {float(p) for p in probs.dropna()}
    ends = {float(np.nextafter(v, 2.0)) for v in vals}
    above = float(np.nextafter(1.0, 2.0))
    return sorted({0.0, *vals, *ends, *extra, above})


def band(links: pd.DataFrame, tau: float, theory: float) -> tuple[int, int]:
    """(rows, correct rows) whose probability lies between tau and the break-even point."""
    has_pred = links["pred_entity_id"].notna() & (links["pred_entity_id"] != "")
    p = links["probability"]
    lo, hi = min(tau, theory), max(tau, theory)
    sel = has_pred & (p >= lo) & (p < hi)
    correct = sel & (links["pred_entity_id"] == links["true_entity_id"])
    return int(sel.sum()), int(correct.sum())


def allowed(n: int, k: int, tau: float, theory: float) -> bool:
    """The evidence test: may the threshold move from break-even to tau?"""
    if n == 0 or tau == theory:
        return True
    lo, hi = wilson(k, n)
    return lo >= theory if tau < theory else hi < theory


def cost_curve(links: pd.DataFrame, c_fm: float, c_mm: float) -> pd.DataFrame:
    theory = break_even(c_fm, c_mm)
    rows = []
    for tau in candidate_thresholds(links["probability"], (theory,)):
        fm, mm = outcomes(links, tau)
        n, k = band(links, tau, theory)
        rows.append(
            {
                "threshold": tau,
                "false_merges": fm,
                "missed_matches": mm,
                "cost": c_fm * fm + c_mm * mm,
                "band_n": n,
                "band_correct": k,
                "allowed": allowed(n, k, tau, theory),
            }
        )
    return pd.DataFrame(rows)


def _pick(curve: pd.DataFrame, theory: float, ratio: float) -> ThresholdChoice:
    best = curve["cost"].min()
    ties = curve[curve["cost"] == best].assign(gap=lambda d: (d["threshold"] - theory).abs())
    pick = ties.sort_values(["gap", "threshold"], ascending=[True, False]).iloc[0]
    return ThresholdChoice(
        threshold=float(pick["threshold"]),
        cost=float(pick["cost"]),
        false_merges=int(pick["false_merges"]),
        missed_matches=int(pick["missed_matches"]),
        ratio=ratio,
        theoretical=theory,
        band_n=int(pick["band_n"]),
        band_correct=int(pick["band_correct"]),
    )


def choose_threshold(links: pd.DataFrame, c_fm: float, c_mm: float) -> ThresholdChoice:
    """Lowest expected cost among thresholds that pass the evidence test."""
    curve = cost_curve(links, c_fm, c_mm)
    theory = break_even(c_fm, c_mm)
    return _pick(curve[curve["allowed"]], theory, c_fm / c_mm)


def empirical_minimum(links: pd.DataFrame, c_fm: float, c_mm: float) -> ThresholdChoice:
    """The bare cost minimum without the evidence test. Comparison only."""
    curve = cost_curve(links, c_fm, c_mm)
    return _pick(curve, break_even(c_fm, c_mm), c_fm / c_mm)
