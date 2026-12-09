"""`make territory`: a user's own list goes through the same scoring path as the evaluation
list, with the committed model and policy, and writes its outputs outside the repository's
tracked files."""

from __future__ import annotations

import json

import pandas as pd

from territory.apply import apply, read_list
from territory.config import DERIVED
from territory.exports import THIN_SCHEMA
from territory.messy.generate import load_evaluation_messy
from territory.pipeline import EVAL_ACCOUNTS_FILE, LIST_COLUMNS


def test_a_user_list_is_scored_like_the_evaluation_list(tmp_path) -> None:
    rows = load_evaluation_messy().head(12)
    src = tmp_path / "accounts.csv"
    # A CRM export: no row ids, no is_synthetic column, extra columns ignored.
    rows.drop(columns=["row_id", "is_synthetic"]).assign(owner="someone").to_csv(src, index=False)
    out = apply(src, out=tmp_path / "out")

    got = pd.read_csv(out / "accounts.csv", dtype={"row_id": str})
    assert list(got.columns) == LIST_COLUMNS
    assert list(got["row_id"]) == [f"U{i:04d}" for i in range(1, 13)]
    assert not got["is_synthetic"].any()
    committed = pd.read_csv(DERIVED / EVAL_ACCOUNTS_FILE, dtype={"row_id": str}).head(12)
    for col in ("badge", "key_path", "pred_entity_id", "probability", "confidence"):
        assert got[col].fillna("").astype(str).tolist() == (
            committed[col].fillna("").astype(str).tolist()
        ), col

    import jsonschema

    for line in (out / "thin_coverage_accounts.jsonl").read_text("utf-8").splitlines():
        item = json.loads(line)
        jsonschema.validate(item, THIN_SCHEMA)
        assert item["is_synthetic"] is False
    assert (out / "collect_next_backlog.csv").exists()


def test_read_list_needs_an_account_name_and_unique_ids(tmp_path) -> None:
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"name": ["Acme"]}).to_csv(bad, index=False)
    try:
        read_list(bad)
    except SystemExit as e:
        assert "account_name" in str(e)
    else:
        raise AssertionError("a list without account_name was accepted")
    dup = tmp_path / "dup.csv"
    pd.DataFrame({"row_id": ["1", "1"], "account_name": ["A", "B"]}).to_csv(dup, index=False)
    try:
        read_list(dup)
    except SystemExit as e:
        assert "unique" in str(e)
    else:
        raise AssertionError("duplicate row ids were accepted")
