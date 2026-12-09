"""Precision, recall, F1 by difficulty class with intervals, and calibration.

- Precision and recall carry Wilson score intervals (95%).
- F1 carries a seeded percentile bootstrap interval (95%, 2,000 resamples). When groups are
  given (the true buying entity of each row), the bootstrap resamples whole groups, because
  rows of one company (duplicates, a parent and its subsidiary) are not independent. A
  bootstrap collapses to one point when every row is right, so the reported F1 interval is
  the wider of the bootstrap interval and the F1 of the precision and recall Wilson bounds.
- Calibration compares the top candidate's link probability with whether that candidate is
  the true entity, in fixed bins, with the Brier score and expected calibration error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

Z95 = 1.959963984540054
BINS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class PRF:
    n_rows: int
    n_matchable: int
    accepted: int
    correct: int
    false_merges: int
    precision: float
    precision_ci: tuple[float, float]
    recall: float
    recall_ci: tuple[float, float]
    f1: float
    f1_ci: tuple[float, float]


def _counts(df: pd.DataFrame) -> tuple[int, int, int, int]:
    accepted = df["accepted"].to_numpy(bool)
    correct = accepted & (df["pred_entity_id"] == df["true_entity_id"]).to_numpy(bool)
    matchable = (df["true_entity_id"] != "").to_numpy(bool)
    return (
        int(matchable.sum()),
        int(accepted.sum()),
        int(correct.sum()),
        int((accepted & ~correct).sum()),
    )


def _f1(matchable: int, accepted: int, correct: int) -> float:
    if accepted == 0 or matchable == 0:
        return math.nan
    p, r = correct / accepted, correct / matchable
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def _harmonic(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def prf(df: pd.DataFrame, seed: int, n_boot: int = 2000, groups: str | None = None) -> PRF:
    """df columns: accepted (bool), pred_entity_id, true_entity_id ('' when none), and the
    `groups` column when given (resampling unit for the F1 bootstrap; rows are the unit
    otherwise)."""
    matchable, accepted, correct, fm = _counts(df)
    p = correct / accepted if accepted else math.nan
    r = correct / matchable if matchable else math.nan
    f1 = _f1(matchable, accepted, correct)
    acc = df["accepted"].to_numpy(bool)
    cor = acc & (df["pred_entity_id"] == df["true_entity_id"]).to_numpy(bool)
    mat = (df["true_entity_id"] != "").to_numpy(bool)
    unit = df[groups].astype(str).to_numpy() if groups else np.arange(len(df)).astype(str)
    sums = (
        pd.DataFrame({"u": unit, "m": mat, "a": acc, "c": cor})
        .groupby("u", sort=True)[["m", "a", "c"]]
        .sum()
        .to_numpy(int)
    )
    rng = np.random.default_rng(seed)
    boots = []
    n = len(df)
    g = len(sums)
    if n and not math.isnan(f1):
        for _ in range(n_boot):
            m, a, c = sums[rng.integers(0, g, size=g)].sum(axis=0)
            v = _f1(int(m), int(a), int(c))
            if not math.isnan(v):
                boots.append(v)
    f1_ci = (
        (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
        if boots
        else (math.nan, math.nan)
    )
    p_ci, r_ci = wilson(correct, accepted), wilson(correct, matchable)
    if boots and not any(math.isnan(x) for x in (*p_ci, *r_ci)):
        f1_ci = (
            min(f1_ci[0], _harmonic(p_ci[0], r_ci[0])),
            max(f1_ci[1], _harmonic(p_ci[1], r_ci[1])),
        )
    return PRF(
        n_rows=n,
        n_matchable=matchable,
        accepted=accepted,
        correct=correct,
        false_merges=fm,
        precision=p,
        precision_ci=p_ci,
        recall=r,
        recall_ci=r_ci,
        f1=f1,
        f1_ci=f1_ci,
    )


def calibration(
    df: pd.DataFrame, bins: tuple[float, ...] = BINS
) -> tuple[pd.DataFrame, float, float]:
    """df columns: probability (top candidate), top_correct (bool). Rows without a candidate
    are left out. Returns (table, brier, ece)."""
    d = df[df["probability"].notna()].copy()
    if d.empty:
        return pd.DataFrame(), math.nan, math.nan
    p = d["probability"].to_numpy(float)
    y = d["top_correct"].to_numpy(float)
    brier = float(np.mean((p - y) ** 2))
    edges = np.array(bins)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        lo, hi = edges[b], edges[b + 1]
        if n == 0:
            rows.append({"bin": f"[{lo:g}, {hi:g}{']' if hi == 1 else ')'}", "n": 0})
            continue
        k = int(y[m].sum())
        mean_p = float(p[m].mean())
        obs = k / n
        ece += n / len(p) * abs(mean_p - obs)
        ci = wilson(k, n)
        rows.append(
            {
                "bin": f"[{lo:g}, {hi:g}{']' if hi == 1 else ')'}",
                "n": n,
                "mean_probability": mean_p,
                "observed_correct": obs,
                "observed_ci_low": ci[0],
                "observed_ci_high": ci[1],
            }
        )
    return pd.DataFrame(rows), brier, float(ece)
