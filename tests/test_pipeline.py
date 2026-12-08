"""The pipeline is deterministic: a rerun reproduces every committed output byte for byte."""

from __future__ import annotations

import json

import pytest

from territory.backlog import backlog
from territory.config import DERIVED, EXPORTS
from territory.exports import BACKLOG_FILE, THIN_FILE, thin_coverage_rows
from territory.pipeline import ACCOUNT_COLUMNS, ACCOUNTS_FILE, POLICY_FILE, run
from territory.universe.unify import load_universe


@pytest.fixture(scope="module")
def rerun():
    return run(write=False)


def test_accounts_match_committed(rerun) -> None:
    fresh = rerun.accounts[ACCOUNT_COLUMNS].to_csv(index=False)
    assert fresh == (DERIVED / ACCOUNTS_FILE).read_text("utf-8")


def test_policy_matches_committed(rerun) -> None:
    committed = json.loads((DERIVED / POLICY_FILE).read_text("utf-8"))
    assert json.loads(json.dumps(rerun.policy, default=str)) == committed


def test_exports_match_committed(rerun) -> None:
    uni = load_universe()
    rows = thin_coverage_rows(rerun.accounts, uni)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    assert text == (EXPORTS / THIN_FILE).read_text("utf-8")
    bl = backlog(rerun.accounts, rerun.slots)
    assert bl.to_csv(index=False) == (EXPORTS / BACKLOG_FILE).read_text("utf-8")


def test_every_row_is_kept_and_labeled(rerun) -> None:
    acc = rerun.accounts
    assert len(acc) == 200 and acc["row_id"].is_unique
    assert acc["is_synthetic"].astype(str).eq("True").all()
    unresolved = acc["linked_entity_id"].isna()
    assert acc.loc[unresolved, "rollup_reason"].str.startswith("unresolved").all()
    shown = acc["badge"].isin(["High", "Medium"])
    assert acc.loc[shown, "accepted"].all(), "facts shown for a link below the threshold"


def test_scores_are_separate_and_bounded(rerun) -> None:
    acc = rerun.accounts
    for col in ("coverage", "confidence"):
        assert acc[col].between(0, 1).all(), col
    fr = acc["freshness"].dropna()
    assert fr.between(0, 1).all()
