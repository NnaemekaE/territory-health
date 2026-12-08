"""Choose the merge threshold that minimizes expected cost (ADR 001).

A row's top candidate is accepted when its link probability is at or above the threshold.
- False merge: an accepted link to the wrong entity, or a link for a row with no true match.
- Missed match: a row with a true match in the universe that ends without the correct link.
Expected cost = C_false_merge x false merges + C_missed_match x missed matches.

For calibrated probabilities, accepting a link is worth it when p >= r / (1 + r), where r is
the cost ratio. The empirical minimum on the training split is what the pipeline uses; the
theoretical cutoff is reported next to it.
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


def candidate_thresholds(probs: pd.Series) -> list[float]:
    vals = sorted({float(p) for p in probs.dropna()} | {0.0})
    return vals + [float(np.nextafter(1.0, 2.0))]  # just above 1 accepts nothing


def cost_curve(links: pd.DataFrame, c_fm: float, c_mm: float) -> pd.DataFrame:
    rows = []
    for tau in candidate_thresholds(links["probability"]):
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
    """Lowest expected cost; ties go to the highest threshold (the more cautious choice)."""
    curve = cost_curve(links, c_fm, c_mm)
    best = curve["cost"].min()
    pick = curve[curve["cost"] == best].sort_values("threshold").iloc[-1]
    ratio = c_fm / c_mm
    return ThresholdChoice(
        threshold=float(pick["threshold"]),
        cost=float(pick["cost"]),
        false_merges=int(pick["false_merges"]),
        missed_matches=int(pick["missed_matches"]),
        ratio=ratio,
        theoretical=ratio / (1.0 + ratio),
    )
