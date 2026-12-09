"""Confidence policy: cutoffs fit on training rows, badges, interval-based verdicts."""

from __future__ import annotations

import math

import pandas as pd

from territory.scores.policy import (
    HIGH,
    MEDIUM,
    NOT_FOUND,
    VERIFY,
    Policy,
    badge,
    evaluate_policy,
    fit_policy,
    n_to_confirm,
    verdict,
)


def test_fit_policy_finds_lowest_cutoffs_meeting_targets() -> None:
    conf = [0.99] * 20 + [0.9] * 10 + [0.7] * 10
    correct = [True] * 20 + [True] * 8 + [False] * 2 + [True] * 3 + [False] * 7
    train = pd.DataFrame({"confidence": conf, "correct": correct, "accepted": True})
    pol = fit_policy(train, merge_threshold=0.5)
    assert pol.high_cutoff == 0.99  # 0.9 and above: 28/30 = 0.933 < 0.95
    assert pol.medium_cutoff == 0.9  # 0.7 and above: 31/40 = 0.775 < 0.80
    assert pol.medium_cutoff <= pol.high_cutoff
    assert (pol.high_set_by, pol.medium_set_by) == ("training precision", "training precision")


def test_fit_policy_without_any_qualifying_cutoff() -> None:
    train = pd.DataFrame({"confidence": [0.9] * 10, "correct": [False] * 10, "accepted": True})
    pol = fit_policy(train, 0.5)
    assert math.isinf(pol.high_cutoff) and math.isinf(pol.medium_cutoff)


def test_fit_policy_never_promises_more_than_the_confidence() -> None:
    # Every training link is right, but a link rated 0.40 is not a "High" link.
    train = pd.DataFrame({"confidence": [0.4] * 30, "correct": True, "accepted": True})
    pol = fit_policy(train, merge_threshold=0.3)
    assert pol.high_cutoff == 0.95 and pol.medium_cutoff == 0.80
    assert (pol.high_set_by, pol.medium_set_by) == ("target", "target")


def test_a_cutoff_held_at_the_merge_threshold_says_so() -> None:
    train = pd.DataFrame({"confidence": [0.9] * 30, "correct": True, "accepted": True})
    pol = fit_policy(train, merge_threshold=0.85)
    assert pol.medium_cutoff == 0.85 and pol.medium_set_by == "merge threshold"


def test_badges() -> None:
    pol = Policy(0.95, 0.8, 0.6, 0.95, 0.8)
    assert badge(0.97, True, 0.97, pol) == HIGH
    assert badge(0.85, True, 0.85, pol) == MEDIUM
    assert badge(0.97, False, 0.55, pol) == VERIFY  # below the merge threshold: no facts
    assert badge(0.0, False, 0.2, pol) == NOT_FOUND
    assert badge(0.0, False, None, pol) == NOT_FOUND


def test_an_accepted_link_below_medium_is_never_no_public_match() -> None:
    pol = Policy(0.95, 0.8, 0.3, 0.95, 0.8)
    assert badge(0.45, True, 0.45, pol) == VERIFY
    assert badge(0.35, True, 0.35, pol) == VERIFY  # below the 0.5 floor, but a link exists


def test_evaluate_policy_reports_every_badge() -> None:
    pol = Policy(0.95, 0.8, 0.6, 0.95, 0.8)
    held = pd.DataFrame(
        {
            "badge": [HIGH, HIGH, MEDIUM, VERIFY, NOT_FOUND],
            "correct": [True, False, True, False, False],
            "has_truth": [True, True, True, True, False],
        }
    )
    t = evaluate_policy(held, pol).set_index("badge")
    assert list(t.index) == [HIGH, MEDIUM, VERIFY, NOT_FOUND]
    assert t.loc[HIGH, "precision"] == 0.5 and t.loc[HIGH, "verdict"] == "below target"
    # One right Medium account: 100%, but the interval spans the target.
    assert t.loc[MEDIUM, "verdict"] == "not confirmed"
    assert t.loc[MEDIUM, "n_to_confirm"] == 16
    assert bool(t.loc[VERIFY, "facts_shown"]) is False


def test_verdicts_read_the_interval_not_the_point_estimate() -> None:
    assert verdict(0, 0, 0.95) is None
    assert verdict(68, 68, 0.95) == "not confirmed"  # 100% observed, lower bound 0.947
    assert verdict(73, 73, 0.95) == "confirmed"
    assert verdict(5, 10, 0.95) == "below target"
    assert (n_to_confirm(0.95), n_to_confirm(0.80)) == (73, 16)
