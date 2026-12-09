"""Choose the merge threshold that minimizes expected cost (ADR 001).

A row's top candidate is accepted when its link probability is at or above the threshold.
- False merge: an accepted link to the wrong entity, or a link for a row with no true match.
- Missed match: a row with a true match in the universe that ends without the correct link.
Expected cost = C_false_merge x false merges + C_missed_match x missed matches.

For calibrated probabilities, accepting a link is worth it when p >= r / (1 + r), where r is
the cost ratio (the break-even threshold). The pipeline evaluates the empirical cost on
out-of-fold probabilities for the training split (`territory.pipeline`), at every observed
probability and at the break-even threshold. The lowest cost wins. The cost is flat between
two observed probabilities, so a whole stretch of thresholds can tie; the tie goes to the
point of that stretch closest to the break-even threshold, then to the higher one. When the
data gives no reason to move, the threshold is the break-even point itself; when it does, the
threshold moves only as far as the data requires.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    cost: float
    false_merges: int
    missed_matches: int
    ratio: float
    theoretical: float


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


def break_even(c_fm: float, c_mm: float) -> float:
    r = c_fm / c_mm
    return r / (1.0 + r)


def candidate_thresholds(probs: pd.Series, extra: tuple[float, ...] = ()) -> list[float]:
    """0 (accept all), every observed probability v and the next float above it, any extra
    points, and a value just above 1 (accept nothing).

    The cost is constant for thresholds in (v_k, v_k+1], so v_k+1 is the upper end of a flat
    stretch and the next float above v_k is its lower end."""
    vals = {float(p) for p in probs.dropna()}
    ends = {float(np.nextafter(v, 2.0)) for v in vals}
    above = float(np.nextafter(1.0, 2.0))
    return sorted({0.0, *vals, *ends, *extra, above})


def cost_curve(links: pd.DataFrame, c_fm: float, c_mm: float) -> pd.DataFrame:
    rows = []
    for tau in candidate_thresholds(links["probability"], (break_even(c_fm, c_mm),)):
        fm, mm = outcomes(links, tau)
        rows.append(
            {
                "threshold": tau,
                "false_merges": fm,
                "missed_matches": mm,
                "cost": c_fm * fm + c_mm * mm,
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(links: pd.DataFrame, c_fm: float, c_mm: float) -> ThresholdChoice:
    """Lowest expected cost; ties go to the threshold closest to break-even, then higher."""
    curve = cost_curve(links, c_fm, c_mm)
    best = curve["cost"].min()
    theory = break_even(c_fm, c_mm)
    ties = curve[curve["cost"] == best].assign(gap=lambda d: (d["threshold"] - theory).abs())
    pick = ties.sort_values(["gap", "threshold"], ascending=[True, False]).iloc[0]
    return ThresholdChoice(
        threshold=float(pick["threshold"]),
        cost=float(pick["cost"]),
        false_merges=int(pick["false_merges"]),
        missed_matches=int(pick["missed_matches"]),
        ratio=c_fm / c_mm,
        theoretical=theory,
    )
