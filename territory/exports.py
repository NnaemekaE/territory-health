"""Exports for other tools and for the data team.

- exports/thin_coverage_accounts.jsonl: the cross-repo contract. One JSON object per account
  whose coverage is at most THIN_COVERAGE (ASSUMPTION, territory/config.py) or whose badge
  withholds facts. Fields: raw_name, resolved_id_type (cik, lei, qid, none), resolved_id (or
  null), coverage, freshness, confidence, missing_slots, badge, is_synthetic. Schema:
  exports/thin_coverage_accounts.schema.json. The cross-repo contract fixes the file name, so
  it does not carry SYNTHETIC; every row from this repository's list is SYNTHETIC and says so
  in is_synthetic.
- exports/collect_next_backlog_SYNTHETIC.csv: the ranked collect-next backlog.
- data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv: a seeded sample of links for a person
  to check. The verdict columns are empty: PENDING HUMAN LABELS. Nothing fills them in code.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from territory.config import EXPORTS, SEED, SYNTH, THIN_COVERAGE
from territory.frames import nonempty
from territory.scores.policy import NOT_FOUND, VERIFY

THIN_FILE = "thin_coverage_accounts.jsonl"
THIN_SCHEMA_FILE = "thin_coverage_accounts.schema.json"
BACKLOG_FILE = "collect_next_backlog_SYNTHETIC.csv"
AUDIT_FILE = "human_audit_TEMPLATE_SYNTHETIC.csv"
AUDIT_PER_BADGE = 20
AUDIT_STATUS = "PENDING HUMAN LABELS"
AUDIT_COLUMNS = [
    "row_id",
    "account_name",
    "badge",
    "key_path",
    "candidate_entity_id",
    "candidate_name",
    "link_probability",
    "human_verdict",
    "human_correct_entity_id",
    "reviewer",
    "reviewed_on",
    "label_status",
    "is_synthetic",
]

THIN_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "thin_coverage_accounts.schema.json",
    "title": "Thin-coverage account (territory-health export)",
    "description": (
        "One account whose coverage is thin or whose badge withholds facts. Rows produced from "
        "the repository's SYNTHETIC territory list carry is_synthetic=true; the file name is "
        "fixed by the cross-repo contract."
    ),
    "type": "object",
    "additionalProperties": False,
    "required": [
        "raw_name",
        "resolved_id_type",
        "resolved_id",
        "coverage",
        "freshness",
        "confidence",
        "missing_slots",
        "badge",
        "is_synthetic",
    ],
    "properties": {
        "raw_name": {"type": "string", "minLength": 1},
        "resolved_id_type": {"enum": ["cik", "lei", "qid", "none"]},
        "resolved_id": {"type": ["string", "null"]},
        "coverage": {"type": "number", "minimum": 0, "maximum": 1},
        "freshness": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "missing_slots": {
            "type": "array",
            "items": {
                "enum": [
                    "identity",
                    "annual_financials",
                    "leadership_12m",
                    "event_90d",
                    "hierarchy",
                ]
            },
            "uniqueItems": True,
        },
        "badge": {"enum": ["High", "Medium", "Verify before quoting", "No public match"]},
        "is_synthetic": {"type": "boolean"},
    },
}


def _num(x) -> float | None:
    if x is None:
        return None
    v = float(x)
    return None if math.isnan(v) else round(v, 4)


def resolved_id(entity_id: str | None, uni_by_id: dict[str, dict]) -> tuple[str, str | None]:
    if not nonempty(entity_id):
        return "none", None
    e = uni_by_id.get(entity_id, {})
    for key in ("cik", "lei", "qid"):
        if nonempty(e.get(key)):
            return key, e[key]
    return "none", None


def thin_coverage_rows(accounts: pd.DataFrame, uni: pd.DataFrame) -> list[dict]:
    by_id = {r["entity_id"]: r for r in uni.to_dict("records")}
    rows = []
    for a in accounts.sort_values("row_id").to_dict("records"):
        cov = float(a["coverage"])
        if not (cov <= THIN_COVERAGE or a["badge"] in (VERIFY, NOT_FOUND)):
            continue
        kind, rid = resolved_id(a["linked_entity_id"], by_id)
        rows.append(
            {
                "raw_name": a["account_name"],
                "resolved_id_type": kind,
                "resolved_id": rid,
                "coverage": _num(cov),
                "freshness": _num(a["freshness"]),
                "confidence": _num(a["confidence"]),
                "missing_slots": json.loads(a["missing_slots"]),
                "badge": a["badge"],
                "is_synthetic": str(a.get("is_synthetic", True)) == "True",
            }
        )
    return rows


def audit_template(accounts: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Up to AUDIT_PER_BADGE links per badge that shows or names a candidate, seeded.

    human_verdict (correct, incorrect, unsure), human_correct_entity_id, reviewer, and
    reviewed_on stay empty until a person fills them in."""
    rng = np.random.default_rng([seed, 31])
    rows = []
    for b in ("High", "Medium", VERIFY):
        pool = accounts[(accounts["badge"] == b) & accounts["pred_entity_id"].map(nonempty).notna()]
        pool = pool.sort_values("row_id")
        k = min(AUDIT_PER_BADGE, len(pool))
        pick = sorted(rng.choice(len(pool), size=k, replace=False).tolist()) if k else []
        for a in pool.iloc[pick].to_dict("records"):
            rows.append(
                {
                    "row_id": a["row_id"],
                    "account_name": a["account_name"],
                    "badge": b,
                    "key_path": a["key_path"],
                    "candidate_entity_id": a["pred_entity_id"],
                    "candidate_name": a["pred_name"],
                    "link_probability": _num(a["probability"]),
                    "human_verdict": "",
                    "human_correct_entity_id": "",
                    "reviewer": "",
                    "reviewed_on": "",
                    "label_status": AUDIT_STATUS,
                    "is_synthetic": True,
                }
            )
    return pd.DataFrame(rows, columns=AUDIT_COLUMNS)


def write_exports(accounts: pd.DataFrame, uni: pd.DataFrame, backlog: pd.DataFrame) -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    rows = thin_coverage_rows(accounts, uni)
    with open(EXPORTS / THIN_FILE, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=False) + "\n")
    (EXPORTS / THIN_SCHEMA_FILE).write_text(json.dumps(THIN_SCHEMA, indent=2) + "\n", "utf-8")
    backlog.to_csv(EXPORTS / BACKLOG_FILE, index=False)
    SYNTH.mkdir(parents=True, exist_ok=True)
    audit_template(accounts).to_csv(SYNTH / AUDIT_FILE, index=False)
