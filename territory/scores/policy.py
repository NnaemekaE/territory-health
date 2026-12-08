"""The confidence policy: one badge and one instruction per account for the seller.

Cutoffs are set on the training split and checked on the held-out split:
- High: confidence at or above the lowest cutoff whose training precision is at least
  TARGET_PRECISION_HIGH (with at least MIN_N accepted rows above it).
- Medium: confidence at or above the merge threshold and the lowest cutoff whose training
  precision is at least TARGET_PRECISION_MEDIUM.
- Below Medium the seller sees "Verify before quoting" and no facts (the abstain rule).
- When the best candidate is below NOT_FOUND_FLOOR, the record starts empty.

The held-out split then reports the observed precision of each badge with a Wilson interval,
and whether it meets its target. A badge that misses its target on held-out data is reported
as failing, not adjusted after the fact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from territory.config import TARGET_PRECISION_HIGH, TARGET_PRECISION_MEDIUM
from territory.evaluate.metrics import wilson

HIGH, MEDIUM, VERIFY, NOT_FOUND = "High", "Medium", "Verify before quoting", "No public match"
BADGES = (HIGH, MEDIUM, VERIFY, NOT_FOUND)
INSTRUCTIONS = {
    HIGH: "Use these facts. Every one links to its source.",
    MEDIUM: "Use these facts after confirming the legal name with the customer.",
    VERIFY: "Verify before quoting. The match is uncertain, so no facts are shown.",
    NOT_FOUND: "No public record found. The record starts empty; ask discovery questions.",
}
NOT_FOUND_FLOOR = 0.5  # ASSUMPTION
MIN_N = 5


@dataclass(frozen=True)
class Policy:
    high_cutoff: float
    medium_cutoff: float
    merge_threshold: float
    target_high: float
    target_medium: float


def _lowest_cutoff(df: pd.DataFrame, target: float, floor: float) -> float:
    """Lowest confidence c >= floor such that rows with confidence >= c have precision >= target.

    df: confidence, correct (bool), restricted to rows whose link is shown (accepted)."""
    cands = sorted({float(c) for c in df["confidence"] if c >= floor})
    for c in cands:
        sel = df[df["confidence"] >= c]
        if len(sel) >= MIN_N and sel["correct"].mean() >= target:
            return c
    return math.inf


def fit_policy(train: pd.DataFrame, merge_threshold: float) -> Policy:
    """train: confidence, correct, accepted (one row per training account)."""
    shown = train[train["accepted"]]
    medium = _lowest_cutoff(shown, TARGET_PRECISION_MEDIUM, merge_threshold)
    high = _lowest_cutoff(shown, TARGET_PRECISION_HIGH, merge_threshold)
    if medium == math.inf:
        medium = high
    return Policy(high, medium, merge_threshold, TARGET_PRECISION_HIGH, TARGET_PRECISION_MEDIUM)


def badge(confidence: float, accepted: bool, top_probability: float | None, policy: Policy) -> str:
    if accepted and confidence >= policy.high_cutoff:
        return HIGH
    if accepted and confidence >= policy.medium_cutoff:
        return MEDIUM
    if (
        top_probability is not None
        and not math.isnan(top_probability)
        and (top_probability >= NOT_FOUND_FLOOR)
    ):
        return VERIFY
    return NOT_FOUND


def evaluate_policy(heldout: pd.DataFrame, policy: Policy) -> pd.DataFrame:
    """heldout: badge, correct (link shown and right), has_truth. One row per badge."""
    rows = []
    for b in BADGES:
        sel = heldout[heldout["badge"] == b]
        n = len(sel)
        if b in (HIGH, MEDIUM):
            k = int(sel["correct"].sum())
            lo, hi = wilson(k, n)
            target = policy.target_high if b == HIGH else policy.target_medium
            rows.append(
                {
                    "badge": b,
                    "n": n,
                    "facts_shown": True,
                    "correct_links": k,
                    "precision": k / n if n else math.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                    "target": target,
                    "meets_target": (k / n >= target) if n else None,
                    "true_match_existed": int(sel["has_truth"].sum()),
                }
            )
        else:
            rows.append(
                {
                    "badge": b,
                    "n": n,
                    "facts_shown": False,
                    "correct_links": None,
                    "precision": math.nan,
                    "ci_low": math.nan,
                    "ci_high": math.nan,
                    "target": None,
                    "meets_target": None,
                    "true_match_existed": int(sel["has_truth"].sum()),
                }
            )
    return pd.DataFrame(rows)
