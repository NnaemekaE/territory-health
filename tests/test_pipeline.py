"""The pipeline is deterministic: a rerun reproduces every committed output byte for byte."""

from __future__ import annotations

import json

import pytest

from territory.backlog import backlog
from territory.config import DERIVED, EXPORTS
from territory.exports import BACKLOG_FILE, THIN_FILE, thin_coverage_rows
from territory.messy.generate import DEVELOPMENT, TRAIN
from territory.pipeline import (
    ACCOUNT_COLUMNS,
    ACCOUNTS_FILE,
    EVAL_ACCOUNTS_FILE,
    EVAL_NO_CITY_FILE,
    LIST_COLUMNS,
    POLICY_FILE,
    run,
)
from territory.universe.unify import load_universe


@pytest.fixture(scope="module")
def rerun():
    return run(write=False)


def test_accounts_match_committed(rerun) -> None:
    fresh = rerun.accounts[ACCOUNT_COLUMNS].to_csv(index=False)
    assert fresh == (DERIVED / ACCOUNTS_FILE).read_text("utf-8")


def test_evaluation_accounts_match_committed(rerun) -> None:
    for df, name in (
        (rerun.evaluation, EVAL_ACCOUNTS_FILE),
        (rerun.evaluation_no_city, EVAL_NO_CITY_FILE),
    ):
        assert df[LIST_COLUMNS].to_csv(index=False) == (DERIVED / name).read_text("utf-8"), name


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


def test_out_of_fold_scores_exist_only_for_training_rows(rerun) -> None:
    acc = rerun.accounts
    dev = acc[acc["split"] == DEVELOPMENT]
    assert dev["oof_probability"].isna().all() and dev["oof_pred_entity_id"].isna().all()
    train = acc[acc["split"] == TRAIN]
    hard = train["key_path"].str.startswith("hard:")
    # A hard-key training row is scored by its key path's precision on the other folds.
    assert train.loc[hard, "oof_probability"].between(0, 1).all()
    assert train.loc[hard, "oof_pred_entity_id"].equals(train.loc[hard, "pred_entity_id"])
    scored = train[~hard & train["pred_entity_id"].notna()]
    assert scored["oof_probability"].notna().all()


def test_policy_never_shows_facts_below_its_targets(rerun) -> None:
    acc, pol = rerun.accounts, rerun.policy["policy"]
    assert pol["high_cutoff"] >= pol["target_high"]
    assert pol["medium_cutoff"] >= pol["target_medium"]
    shown = acc[acc["badge"].isin(["High", "Medium"])]
    assert (shown["confidence"] >= pol["medium_cutoff"] - 1e-6).all()
    below = acc[acc["accepted"] & ~acc["badge"].isin(["High", "Medium"])]
    assert below["badge"].eq("Verify before quoting").all()


def test_sensitivity_row_at_the_cost_ratio_matches_the_accepted_links() -> None:
    from territory.config import COST_FALSE_MERGE
    from territory.evaluate.evaluate import evaluate, load_joined

    ev = evaluate()
    rows = load_joined(EVAL_ACCOUNTS_FILE)
    row = ev.sensitivity[ev.sensitivity["ratio"] == COST_FALSE_MERGE].iloc[0]
    assert row["threshold"] == ev.threshold["threshold"]
    correct = rows["accepted"] & (rows["pred_entity_id"] == rows["true_entity_id"])
    assert row["eval_false_merges"] == int((rows["accepted"] & ~correct).sum())
    assert row["eval_missed"] == int(((rows["true_entity_id"] != "") & ~correct).sum())


def test_the_pipeline_never_reads_evaluation_labels(monkeypatch) -> None:
    """Every fitted choice is made before the evaluation list is scored, without its labels."""
    import territory.messy.generate as gen

    def refuse():
        raise AssertionError("the pipeline read the evaluation labels")

    monkeypatch.setattr(gen, "load_evaluation_labels", refuse)
    res = run(write=False)
    assert len(res.evaluation) > 0
