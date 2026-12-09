"""The confidence policy: one badge and one instruction per account for the seller.

Cutoffs are set on out-of-fold scores of the training split and checked on the evaluation
list:
- High: an accepted link with confidence at or above TARGET_PRECISION_HIGH and at or above
  the lowest cutoff whose training precision is at least TARGET_PRECISION_HIGH (with at
  least MIN_N accepted rows above it).
- Medium: the same with TARGET_PRECISION_MEDIUM. Requiring the confidence itself to reach
  the target means a badge never promises more than the link's own probability does.
- Below Medium the seller sees "Verify before quoting" and no facts (the abstain rule). That
  covers an accepted link whose confidence is too low and a best candidate below the merge
  threshold but at or above NOT_FOUND_FLOOR.
- When the best candidate is below NOT_FOUND_FLOOR, the record starts empty.

The evaluation list then reports the observed precision of each badge with a Wilson interval.
The verdict is read from the interval, not the point estimate: "confirmed" when the lower
bound reaches the target, "below target" when the upper bound is under it, and "not
confirmed" when the interval spans the target (too few accounts to tell). A badge that misses
its target is reported as missing, not adjusted after the fact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from territory.config import NOT_FOUND_FLOOR, TARGET_PRECISION_HIGH, TARGET_PRECISION_MEDIUM
from territory.evaluate.metrics import wilson

HIGH, MEDIUM, VERIFY, NOT_FOUND = "High", "Medium", "Verify before quoting", "No public match"
BADGES = (HIGH, MEDIUM, VERIFY, NOT_FOUND)
INSTRUCTIONS = {
    HIGH: "Use these facts. Every one links to its source.",
    MEDIUM: "Use these facts after confirming the legal name with the customer.",
    VERIFY: "Verify before quoting. The match is uncertain, so no facts are shown.",
    NOT_FOUND: "No public record found. The record starts empty; ask discovery questions.",
}
MIN_N = 5


@dataclass(frozen=True)
class Policy:
    high_cutoff: float
    medium_cutoff: float
    merge_threshold: float
    target_high: float
    target_medium: float
    # Which term set each cutoff: "target" (training precision was high enough at every level,
    # so the data did not move it), "merge threshold" (no link below it is shown), or
    # "training precision".
    high_set_by: str = "target"
    medium_set_by: str = "target"


def _lowest_cutoff(df: pd.DataFrame, target: float, floor: float) -> float:
    """Lowest confidence c >= floor such that rows with confidence >= c have precision >= target.

    Candidates are the floor itself and every observed confidence above it.
    df: confidence, correct (bool), restricted to rows whose link is shown (accepted)."""
    cands = sorted({float(floor)} | {float(c) for c in df["confidence"] if c >= floor})
    for c in cands:
        sel = df[df["confidence"] >= c]
        if len(sel) >= MIN_N and sel["correct"].mean() >= target:
            return c
    return math.inf


def fit_policy(train: pd.DataFrame, merge_threshold: float) -> Policy:
    """train: confidence, correct, accepted (one row per training account).

    A badge never promises more than either piece of evidence supports: the cutoff is the
    higher of (a) the lowest confidence whose training rows reach the badge's precision target
    and (b) the target itself. So a link the model rates at 0.70 is never High or Medium, even
    when every training link above 0.70 happened to be right."""
    shown = train[train["accepted"]]
    data_medium = _lowest_cutoff(shown, TARGET_PRECISION_MEDIUM, merge_threshold)
    data_high = _lowest_cutoff(shown, TARGET_PRECISION_HIGH, merge_threshold)
    medium = max(data_medium, TARGET_PRECISION_MEDIUM)
    high = max(data_high, TARGET_PRECISION_HIGH)
    if medium == math.inf:
        medium = high

    def set_by(data: float, target: float) -> str:
        if target >= data:
            return "target"
        return "merge threshold" if data == merge_threshold else "training precision"

    return Policy(
        high,
        medium,
        merge_threshold,
        TARGET_PRECISION_HIGH,
        TARGET_PRECISION_MEDIUM,
        set_by(data_high, TARGET_PRECISION_HIGH),
        set_by(data_medium, TARGET_PRECISION_MEDIUM),
    )


def verdict(k: int, n: int, target: float) -> str | None:
    """Read the target from the Wilson interval, not the point estimate."""
    if n == 0:
        return None
    lo, hi = wilson(k, n)
    if lo >= target:
        return "confirmed"
    if hi < target:
        return "below target"
    return "not confirmed"


def n_to_confirm(target: float) -> int:
    """Accounts needed, all of them right, before the Wilson lower bound reaches the target."""
    n = 1
    while wilson(n, n)[0] < target:
        n += 1
    return n


def badge(confidence: float, accepted: bool, top_probability: float | None, policy: Policy) -> str:
    if accepted and confidence >= policy.high_cutoff:
        return HIGH
    if accepted and confidence >= policy.medium_cutoff:
        return MEDIUM
    if accepted or (
        top_probability is not None
        and not math.isnan(top_probability)
        and (top_probability >= NOT_FOUND_FLOOR)
    ):
        return VERIFY
    return NOT_FOUND


def evaluate_policy(scored: pd.DataFrame, policy: Policy) -> pd.DataFrame:
    """scored: badge, correct (link shown and right), has_truth. One row per badge."""
    rows = []
    for b in BADGES:
        sel = scored[scored["badge"] == b]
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
                    "verdict": verdict(k, n, target),
                    "n_to_confirm": n_to_confirm(target),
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
                    "verdict": None,
                    "n_to_confirm": None,
                    "true_match_existed": int(sel["has_truth"].sum()),
                }
            )
    return pd.DataFrame(rows)
