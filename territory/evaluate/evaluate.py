"""Evaluation tables computed from committed outputs (accounts, labels, policy).

Everything here reads files; nothing retrains. The README and the page take their numbers
from these tables through `make results`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from territory.config import (
    COST_FALSE_MERGE,
    COST_MISSED_MATCH,
    DERIVED,
    DIFFICULTY_CLASSES,
    SEED,
)
from territory.evaluate.metrics import calibration, prf
from territory.messy.generate import load_labels
from territory.pipeline import ACCOUNTS_FILE, POLICY_FILE
from territory.resolve.rollup import rollup, true_distinct_buying_entities
from territory.resolve.threshold import outcomes
from territory.scores.policy import Policy, evaluate_policy
from territory.universe.unify import load_universe


@dataclass
class Evaluation:
    by_class: pd.DataFrame
    overall: dict[str, Any]
    calibration: pd.DataFrame
    brier: float
    ece: float
    threshold: dict[str, Any]
    sensitivity: pd.DataFrame
    break_even: dict[str, Any]
    rollup: dict[str, Any]
    policy_table: pd.DataFrame
    policy: dict[str, Any]
    key_paths: dict[str, Any]
    splits: pd.DataFrame


def load_joined() -> pd.DataFrame:
    acc = pd.read_csv(DERIVED / ACCOUNTS_FILE, dtype={"row_id": str})
    lab = load_labels()
    df = acc.merge(
        lab[["row_id", "difficulty_class", "true_entity_id", "true_buying_entity_id"]], on="row_id"
    )
    df["true_entity_id"] = df["true_entity_id"].fillna("")
    df["pred_entity_id"] = df["pred_entity_id"].fillna("")
    df["accepted"] = df["accepted"].astype(bool)
    return df


def _prf_row(name: str, df: pd.DataFrame, seed: int) -> dict[str, Any]:
    m = prf(df, seed)
    return {
        "class": name,
        "n": m.n_rows,
        "matchable": m.n_matchable,
        "links_shown": m.accepted,
        "correct": m.correct,
        "false_merges": m.false_merges,
        "precision": m.precision,
        "precision_lo": m.precision_ci[0],
        "precision_hi": m.precision_ci[1],
        "recall": m.recall,
        "recall_lo": m.recall_ci[0],
        "recall_hi": m.recall_ci[1],
        "f1": m.f1,
        "f1_lo": m.f1_ci[0],
        "f1_hi": m.f1_ci[1],
    }


def evaluate() -> Evaluation:
    df = load_joined()
    policy_doc = json.loads((DERIVED / POLICY_FILE).read_text("utf-8"))
    held = df[df["split"] == "heldout"]

    rows = [
        _prf_row(c, held[held["difficulty_class"] == c], SEED + i)
        for i, c in enumerate(DIFFICULTY_CLASSES)
    ]
    by_class = pd.DataFrame(rows)
    overall = _prf_row("all classes", held, SEED + 100)

    cal_in = held.assign(
        probability=held["probability"],
        top_correct=(held["pred_entity_id"] == held["true_entity_id"])
        & (held["pred_entity_id"] != ""),
    )
    cal, brier, ece = calibration(cal_in)

    # Thresholds per cost ratio were chosen by the pipeline on out-of-fold training scores;
    # here they are applied to the held-out rows.
    hl = held.assign(pred_entity_id=held["pred_entity_id"].replace("", None))
    sens = []
    for ch in policy_doc["threshold_sensitivity"]:
        fm, mm = outcomes(hl, ch["threshold"])
        sens.append(
            {
                "ratio": ch["ratio"],
                "threshold": ch["threshold"],
                "theoretical": ch["theoretical"],
                "train_false_merges": ch["false_merges"],
                "train_missed": ch["missed_matches"],
                "heldout_false_merges": fm,
                "heldout_missed": mm,
            }
        )
    be = policy_doc["break_even_comparison"]
    be_fm, be_mm = outcomes(hl, be["threshold"])
    break_even_row = {
        "threshold": be["threshold"],
        "train_false_merges": be["false_merges"],
        "train_missed": be["missed_matches"],
        "heldout_false_merges": be_fm,
        "heldout_missed": be_mm,
    }
    sensitivity = pd.DataFrame(sens)

    uni = load_universe()
    acc = df[["row_id", "account_name", "linked_entity_id"]].copy()
    acc["linked_entity_id"] = acc["linked_entity_id"].where(acc["linked_entity_id"].notna(), None)
    _, summary = rollup(acc, uni)
    lab = load_labels()
    no_fin_mask = df["missing_slots"].map(lambda s: "annual_financials" in json.loads(s))
    no_fin = int(no_fin_mask.sum())
    no_fin_unresolved = int((no_fin_mask & df["linked_entity_id"].isna()).sum())
    resolved = df[df["linked_entity_id"].notna()]
    right_buyer = int((resolved["buying_entity_id"] == resolved["true_buying_entity_id"]).sum())
    rollup_info = {
        "rows": summary.rows,
        "resolved_rows": summary.resolved_rows,
        "unresolved_rows": summary.unresolved_rows,
        "resolved_buying_entities": summary.resolved_buying_entities,
        "distinct_buying_entities": summary.distinct_buying_entities,
        "rows_rolled_into_another": summary.rows_rolled_into_another,
        "true_distinct_buying_entities": true_distinct_buying_entities(lab),
        "rows_without_public_financial_source": no_fin,
        "resolved_rows_without_public_financial_source": no_fin - no_fin_unresolved,
        "unresolved_rows_without_public_financial_source": no_fin_unresolved,
        "resolved_rows_with_right_buying_entity": right_buyer,
    }

    pol = Policy(**policy_doc["policy"])
    held_pol = held.assign(
        correct=held["accepted"] & (held["pred_entity_id"] == held["true_entity_id"]),
        has_truth=held["true_entity_id"] != "",
    )
    policy_table = evaluate_policy(held_pol, pol)

    splits = df.groupby(["difficulty_class", "split"]).size().unstack(fill_value=0)
    splits = splits.reindex(list(DIFFICULTY_CLASSES)).reset_index()

    thr = dict(policy_doc["threshold"])
    thr["cost_false_merge"] = COST_FALSE_MERGE
    thr["cost_missed_match"] = COST_MISSED_MATCH
    return Evaluation(
        by_class=by_class,
        overall=overall,
        calibration=cal,
        brier=brier,
        ece=ece,
        threshold=thr,
        sensitivity=sensitivity,
        break_even=break_even_row,
        rollup=rollup_info,
        policy_table=policy_table,
        policy=policy_doc["policy"],
        key_paths=policy_doc["key_paths"],
        splits=splits,
    )
