"""Evaluation tables computed from committed outputs (accounts, labels, policy).

Everything here reads files; nothing retrains. The README and the page take their numbers
from these tables through `make results`.

Three sets of rows, each with labels known by construction:
- evaluation: the evaluation list (data/SYNTHETIC/evaluation_*), drawn with its own seed and
  sharing no company with the main list. No choice was made on it. The headline accuracy
  numbers come from here.
- development: the main list's non-training rows. They were scored during development (an
  earlier matcher was checked on them, and the short-ticker rule was tuned on them), so they
  are not a clean test. Reported as development numbers only.
- train: the rows every fitted choice was made on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from territory.config import (
    AS_OF,
    COST_FALSE_MERGE,
    COST_MISSED_MATCH,
    DERIVED,
    DIFFICULTY_CLASSES,
    SEED,
)
from territory.evaluate.metrics import calibration, prf
from territory.messy.generate import (
    DEVELOPMENT,
    EVALUATION,
    TRAIN,
    load_evaluation_labels,
    load_labels,
)
from territory.pipeline import (
    ACCOUNTS_FILE,
    EVAL_ACCOUNTS_FILE,
    EVAL_NO_CITY_FILE,
    POLICY_FILE,
)
from territory.resolve.rollup import true_distinct_buying_entities
from territory.resolve.threshold import outcomes
from territory.resolve.twins import canonical_labels, canonical_map, twin_groups
from territory.scores.policy import BADGES, Policy, evaluate_policy
from territory.scores.slots import OUTSIDE_POOL, load_public_facts, slot_table
from territory.universe.unify import load_universe

ANNUAL = "annual_financials"


@dataclass
class SplitEval:
    """Accuracy on one set of rows."""

    name: str
    rows: int
    by_class: pd.DataFrame
    overall: dict[str, Any]
    calibration: pd.DataFrame
    brier: float
    ece: float
    policy_table: pd.DataFrame
    badges: dict[str, int]


@dataclass
class Evaluation:
    evaluation: SplitEval
    development: SplitEval
    no_city: SplitEval
    threshold: dict[str, Any]
    sensitivity: pd.DataFrame
    territory: dict[str, Any]
    evaluation_territory: dict[str, Any]
    policy: dict[str, Any]
    key_paths: dict[str, Any]
    splits: pd.DataFrame
    twins: dict[str, int] = field(default_factory=dict)


def _join(acc: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    cols = ["row_id", "difficulty_class", "true_entity_id", "true_buying_entity_id"]
    lab = labels[[*cols, "split"]].rename(columns={"split": "label_split"})
    df = acc.drop(columns=["split"], errors="ignore").merge(lab, on="row_id")
    df["split"] = df.pop("label_split")
    df["true_entity_id"] = df["true_entity_id"].fillna("")
    df["true_buying_entity_id"] = df["true_buying_entity_id"].fillna("")
    df["pred_entity_id"] = df["pred_entity_id"].fillna("")
    df["accepted"] = df["accepted"].astype(bool)
    # Resampling unit for the F1 bootstrap: the true buying entity, or the row itself.
    df["cluster"] = df["true_buying_entity_id"].where(
        df["true_buying_entity_id"] != "", "row:" + df["row_id"]
    )
    return df


def load_joined(name: str = ACCOUNTS_FILE) -> pd.DataFrame:
    """Accounts joined with their labels (canonical entity ids)."""
    cmap = canonical_map(load_universe())
    acc = pd.read_csv(DERIVED / name, dtype={"row_id": str})
    raw = load_labels() if name == ACCOUNTS_FILE else load_evaluation_labels()
    return _join(acc, canonical_labels(raw, cmap))


def _prf_row(name: str, df: pd.DataFrame, seed: int) -> dict[str, Any]:
    m = prf(df, seed, groups="cluster")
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


def split_eval(name: str, df: pd.DataFrame, pol: Policy) -> SplitEval:
    rows = [
        _prf_row(c, df[df["difficulty_class"] == c], SEED + i)
        for i, c in enumerate(DIFFICULTY_CLASSES)
    ]
    cal_in = df.assign(
        top_correct=(df["pred_entity_id"] == df["true_entity_id"]) & (df["pred_entity_id"] != "")
    )
    cal, brier, ece = calibration(cal_in)
    scored = df.assign(
        correct=df["accepted"] & (df["pred_entity_id"] == df["true_entity_id"]),
        has_truth=df["true_entity_id"] != "",
    )
    counts = df["badge"].value_counts()
    return SplitEval(
        name=name,
        rows=len(df),
        by_class=pd.DataFrame(rows),
        overall=_prf_row("all classes", df, SEED + 100),
        calibration=cal,
        brier=brier,
        ece=ece,
        policy_table=evaluate_policy(scored, pol),
        badges={b: int(counts.get(b, 0)) for b in BADGES},
    )


def _links(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(pred_entity_id=df["pred_entity_id"].replace("", None))


def sensitivity_table(policy_doc: dict[str, Any], ev: pd.DataFrame) -> pd.DataFrame:
    """Per cost ratio: the threshold each rule chose on training rows, and what it does on the
    evaluation list. The evaluation outcomes are reported, never used to choose."""
    ev_links = _links(ev)
    rows = []
    pairs = zip(
        policy_doc["threshold_sensitivity"], policy_doc["previous_rule_sensitivity"], strict=True
    )
    for new, old in pairs:
        ratio = float(new["ratio"])
        fm, mm = outcomes(ev_links, new["threshold"])
        ofm, omm = outcomes(ev_links, old["threshold"])
        rows.append(
            {
                "ratio": ratio,
                "threshold": new["threshold"],
                "theoretical": new["theoretical"],
                "train_false_merges": new["false_merges"],
                "train_missed": new["missed_matches"],
                "eval_false_merges": fm,
                "eval_missed": mm,
                "eval_cost": ratio * COST_MISSED_MATCH * fm + COST_MISSED_MATCH * mm,
                "previous_threshold": old["threshold"],
                "previous_band_n": old["band_n"],
                "previous_band_correct": old["band_correct"],
                "previous_eval_false_merges": ofm,
                "previous_eval_missed": omm,
                "previous_eval_cost": ratio * COST_MISSED_MATCH * ofm + COST_MISSED_MATCH * omm,
            }
        )
    return pd.DataFrame(rows)


def territory_summary(
    df: pd.DataFrame, annual_missing: set[str], not_fetched: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """The roll-up view of one list, from its committed accounts.

    annual_missing: entity ids with no annual financials in the sources this tool reads
    (SEC only), because they are not SEC filers. not_fetched: SEC filers whose financials
    exist but sit outside the fetched pool; they are counted apart, never as missing."""
    resolved = df[df["linked_entity_id"].notna()]
    unresolved = df[df["linked_entity_id"].isna()]
    buyers = sorted(set(resolved["buying_entity_id"]))
    buyers_missing = [b for b in buyers if b in annual_missing]
    rows_missing = int(resolved["linked_entity_id"].isin(annual_missing).sum())
    right = int((resolved["buying_entity_id"] == resolved["true_buying_entity_id"]).sum())
    group = resolved["buying_entity_id"].value_counts()
    counts = df["badge"].value_counts()
    return {
        "rows": len(df),
        "rows_by_split": {k: int(v) for k, v in df["split"].value_counts().sort_index().items()},
        "badges": {b: int(counts.get(b, 0)) for b in BADGES},
        "resolved_rows": len(resolved),
        "unresolved_rows": len(unresolved),
        "resolved_buying_entities": len(buyers),
        "distinct_buying_entities": len(buyers) + len(unresolved),
        # Rows the roll-up flags: linked to a subsidiary, or a further row of a buying entity.
        "rows_flagged_by_rollup": int(resolved["is_rolled_up"].astype(str).eq("True").sum()),
        "rows_adding_no_new_buying_entity": len(resolved) - len(buyers),
        "buying_entities_with_several_rows": int((group > 1).sum()),
        "true_distinct_buying_entities": true_distinct_buying_entities(df),
        "resolved_rows_with_right_buying_entity": right,
        "buying_entities_without_annual_financials": len(buyers_missing),
        "resolved_rows_without_annual_financials": rows_missing,
        "buying_entities_sec_not_fetched": len([b for b in buyers if b in not_fetched]),
    }


def annual_missing_ids(entity_ids: set[str]) -> tuple[set[str], frozenset[str]]:
    """Entities whose annual_financials slot is missing as of AS_OF (SEC sources only):
    (not SEC filers, SEC filers outside the fetched pool)."""
    if not entity_ids:
        return set(), frozenset()
    uni = load_universe()
    st = slot_table(sorted(entity_ids), load_public_facts(uni, AS_OF))
    sel = st[(st["slot"] == ANNUAL) & (st["status"] == "missing")]
    outside = sel["detail"] == OUTSIDE_POOL
    return set(sel.loc[~outside, "entity_id"]), frozenset(sel.loc[outside, "entity_id"])


def evaluate() -> Evaluation:
    policy_doc = json.loads((DERIVED / POLICY_FILE).read_text("utf-8"))
    pol = Policy(**policy_doc["policy"])
    main = load_joined(ACCOUNTS_FILE)
    ev = load_joined(EVAL_ACCOUNTS_FILE)
    no_city = load_joined(EVAL_NO_CITY_FILE)
    dev = main[main["split"] == DEVELOPMENT]

    ids: set[str] = set()
    for d in (main, ev):
        r = d[d["linked_entity_id"].notna()]
        ids |= set(r["linked_entity_id"]) | set(r["buying_entity_id"])
    missing, not_fetched = annual_missing_ids(ids)

    splits = pd.concat([main, ev]).groupby(["difficulty_class", "split"]).size()
    splits = (
        splits.unstack(fill_value=0)
        .reindex(index=list(DIFFICULTY_CLASSES), columns=[TRAIN, DEVELOPMENT, EVALUATION])
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    cmap = canonical_map(load_universe())
    thr = dict(policy_doc["threshold"])
    thr["cost_false_merge"] = COST_FALSE_MERGE
    thr["cost_missed_match"] = COST_MISSED_MATCH
    return Evaluation(
        evaluation=split_eval(EVALUATION, ev, pol),
        development=split_eval(DEVELOPMENT, dev, pol),
        no_city=split_eval("evaluation, city blanked", no_city, pol),
        threshold=thr,
        sensitivity=sensitivity_table(policy_doc, ev),
        territory=territory_summary(main, missing, not_fetched),
        evaluation_territory=territory_summary(ev, missing, not_fetched),
        policy=policy_doc["policy"],
        key_paths=policy_doc["key_paths"],
        splits=splits,
        twins={
            "groups": twin_groups(cmap),
            "entities_folded": sum(1 for e, c in cmap.items() if e != c),
        },
    )
