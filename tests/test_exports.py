"""The cross-repo contract: exports/thin_coverage_accounts.jsonl."""

from __future__ import annotations

import json

import jsonschema
import pandas as pd

from territory.config import EXPORTS
from territory.exports import BACKLOG_FILE, THIN_COVERAGE, THIN_FILE, THIN_SCHEMA, THIN_SCHEMA_FILE
from territory.pipeline import load_accounts

FIELDS = [
    "raw_name",
    "resolved_id_type",
    "resolved_id",
    "coverage",
    "freshness",
    "confidence",
    "missing_slots",
    "badge",
    "is_synthetic",
]


def _rows() -> list[dict]:
    return [json.loads(line) for line in (EXPORTS / THIN_FILE).read_text("utf-8").splitlines()]


def test_schema_file_matches_code() -> None:
    assert json.loads((EXPORTS / THIN_SCHEMA_FILE).read_text("utf-8")) == THIN_SCHEMA
    jsonschema.Draft202012Validator.check_schema(THIN_SCHEMA)


def test_rows_validate_and_carry_exact_fields() -> None:
    rows = _rows()
    assert rows, "no thin-coverage rows exported"
    validator = jsonschema.Draft202012Validator(THIN_SCHEMA)
    for r in rows:
        validator.validate(r)
        assert list(r) == FIELDS
        assert r["is_synthetic"] is True
        assert (r["resolved_id"] is None) == (r["resolved_id_type"] == "none")


def test_selection_rule() -> None:
    acc = load_accounts()
    expect = acc[
        (acc["coverage"] <= THIN_COVERAGE)
        | acc["badge"].isin(["Verify before quoting", "No public match"])
    ]
    assert sorted(r["raw_name"] for r in _rows()) == sorted(expect["account_name"])


def test_backlog_is_labeled_synthetic() -> None:
    bl = pd.read_csv(EXPORTS / BACKLOG_FILE)
    assert "SYNTHETIC" in BACKLOG_FILE and bl["is_synthetic"].all()
    assert list(bl["rank"]) == list(range(1, len(bl) + 1))


def test_audit_template_is_empty_and_pending() -> None:
    from territory.config import SYNTH
    from territory.exports import AUDIT_FILE, AUDIT_STATUS

    audit = pd.read_csv(SYNTH / AUDIT_FILE, dtype=str, keep_default_na=False)
    assert len(audit) > 0
    for col in ("human_verdict", "human_correct_entity_id", "reviewer", "reviewed_on"):
        assert (audit[col] == "").all(), f"{col} must stay empty until a person fills it in"
    assert (audit["label_status"] == AUDIT_STATUS).all()
    assert (audit["is_synthetic"] == "True").all()
