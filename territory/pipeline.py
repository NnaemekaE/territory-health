"""Resolve, roll up, and score the territory (offline; `make pipeline`).

Reads data/public (real identity records) and data/SYNTHETIC (the messy list, its labels,
and an example account priority). Writes data/derived (links, accounts, slots, the trained
model, the policy) and the exports. Everything is deterministic for a fixed seed.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from territory.config import (
    AS_OF,
    COST_FALSE_MERGE,
    COST_MISSED_MATCH,
    DERIVED,
    SEED,
)
from territory.frames import nonempty, objectify
from territory.messy.generate import load_labels, load_messy, load_priority
from territory.resolve.keys import hard_key_links, key_path_probabilities
from territory.resolve.prepare import messy_features, universe_records
from territory.resolve.rollup import rollup
from territory.resolve.splink_model import BLOCKING_RULE_NAMES, predict, save_model, train
from territory.resolve.threshold import choose_threshold
from territory.scores.confidence import confidence
from territory.scores.coverage import coverage
from territory.scores.freshness import add_freshness, freshness
from territory.scores.policy import INSTRUCTIONS, Policy, badge, fit_policy
from territory.scores.slots import FILLED, KNOWN_NONE, load_public_facts, slot_table
from territory.universe.unify import load_universe

ACCOUNTS_FILE = "accounts_SYNTHETIC.csv"
SLOTS_FILE = "entity_slots.csv"  # real public facts about linked entities
CANDIDATES_FILE = "candidates_SYNTHETIC.csv"
# Both are fit on the SYNTHETIC labels.
MODEL_FILE = "splink_model_SYNTHETIC.json"
POLICY_FILE = "policy_SYNTHETIC.json"


@dataclass
class PipelineResult:
    accounts: pd.DataFrame
    slots: pd.DataFrame
    candidates: pd.DataFrame
    model: dict[str, Any]
    policy: dict[str, Any]


def _round(x: float | None, nd: int = 6) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


def score_links(
    left: pd.DataFrame, right: pd.DataFrame, uni: pd.DataFrame, labels: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Hard keys, then Splink on the rest. Returns (links, candidates, model, key paths)."""
    hk = hard_key_links(left, uni)
    kp = key_path_probabilities(hk, labels)
    split = dict(zip(labels["row_id"], labels["split"], strict=True))
    truth = dict(zip(labels["row_id"], labels["true_entity_id"], strict=True))

    residual = left[~left["row_id"].isin(hk["row_id"])].copy()
    residual["_train"] = residual["row_id"].map(split).eq("train")
    rec_by_entity = right.groupby("entity_id")["unique_id"].apply(list).to_dict()
    pairs = [
        {"unique_id_l": rid, "unique_id_r": uid}
        for rid in residual.loc[residual["_train"], "row_id"]
        if truth.get(rid)
        for uid in rec_by_entity.get(truth[rid], [])
    ]
    train_pairs = pd.DataFrame(pairs, columns=["unique_id_l", "unique_id_r"])
    model = train(residual, right, train_pairs)
    pred = predict(residual, right, model)

    ent_of = dict(zip(right["unique_id"], right["entity_id"], strict=True))
    pred["entity_id"] = pred["unique_id_r"].map(ent_of)
    best = (
        pred.sort_values(
            ["unique_id_l", "entity_id", "match_probability", "unique_id_r"],
            ascending=[True, True, False, True],
            kind="stable",
        )
        .groupby(["unique_id_l", "entity_id"], sort=False)
        .head(1)
    )
    best = best.sort_values(
        ["unique_id_l", "match_probability", "entity_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    best["rank"] = best.groupby("unique_id_l").cumcount() + 1
    candidates = best[best["rank"] <= 3].rename(columns={"unique_id_l": "row_id"})[
        ["row_id", "rank", "entity_id", "match_probability", "match_weight", "match_key"]
    ]

    links = []
    for rid in left["row_id"]:
        h = hk[hk["row_id"] == rid]
        if len(h):
            path = h["key_path"].iloc[0]
            links.append(
                {
                    "row_id": rid,
                    "key_path": path,
                    "pred_entity_id": h["entity_id"].iloc[0],
                    "probability": kp[path]["probability"],
                    "runner_up_probability": None,
                    "match_weight": None,
                }
            )
            continue
        c = candidates[candidates["row_id"] == rid]
        if not len(c):
            links.append(
                {
                    "row_id": rid,
                    "key_path": "none: no candidate in any block",
                    "pred_entity_id": None,
                    "probability": None,
                    "runner_up_probability": None,
                    "match_weight": None,
                }
            )
            continue
        top = c.iloc[0]
        links.append(
            {
                "row_id": rid,
                "key_path": f"splink: {BLOCKING_RULE_NAMES[int(top['match_key'])]}",
                "pred_entity_id": top["entity_id"],
                "probability": float(top["match_probability"]),
                "runner_up_probability": float(c.iloc[1]["match_probability"])
                if len(c) > 1
                else None,
                "match_weight": float(top["match_weight"]),
            }
        )
    return objectify(pd.DataFrame(links)), candidates, model, kp


def run(priority_path: Path | None = None, write: bool = True) -> PipelineResult:
    uni = load_universe()
    messy = load_messy()
    labels = load_labels()
    priority = load_priority(priority_path)
    left = messy_features(messy)
    right = universe_records(uni)

    links, candidates, model, kp = score_links(left, right, uni, labels)
    lab = labels.set_index("row_id")
    links["true_entity_id"] = links["row_id"].map(lab["true_entity_id"])
    links["split"] = links["row_id"].map(lab["split"])

    train_links = links[links["split"] == "train"]
    choice = choose_threshold(train_links, COST_FALSE_MERGE, COST_MISSED_MATCH)
    tau = choice.threshold
    has_pred = links["pred_entity_id"].notna()
    links["accepted"] = has_pred & (links["probability"].fillna(-1) >= tau)
    links["linked_entity_id"] = pd.Series(
        [e if a else None for e, a in zip(links["pred_entity_id"], links["accepted"], strict=True)],
        index=links.index,
        dtype=object,
    )

    accounts = objectify(
        messy.merge(priority, on="row_id", how="left").merge(
            links.drop(columns=["true_entity_id"]), on="row_id"
        )
    )
    rolled, _ = rollup(accounts[["row_id", "account_name", "linked_entity_id"]], uni)
    accounts = objectify(
        accounts.merge(
            rolled[
                ["row_id", "buying_entity_id", "rollup_reason", "is_rolled_up", "buying_group_size"]
            ],
            on="row_id",
        )
    )

    # Scores for every linked entity, as of AS_OF.
    pf = load_public_facts(uni, AS_OF)
    linked = sorted({e for e in accounts["linked_entity_id"] if nonempty(e)})
    slots = add_freshness(slot_table(linked, pf), uni, AS_OF)
    cov = coverage(slots) if len(slots) else pd.Series(dtype=float)
    fr = freshness(slots) if len(slots) else pd.Series(dtype=float)
    ents = {r["entity_id"]: r for r in uni.to_dict("records")}

    conf, why = [], []
    for r in accounts.to_dict("records"):
        e = ents.get(r["pred_entity_id"]) if nonempty(r["pred_entity_id"]) else None
        p = r["probability"]
        c, w = confidence(None if p is None or pd.isna(p) else float(p), e, via_parent=False)
        conf.append(c)
        why.append(w)
    accounts["confidence"] = conf
    accounts["confidence_set_by"] = why
    accounts["coverage"] = accounts["linked_entity_id"].map(
        lambda e: cov.get(e, 0.0) if nonempty(e) else 0.0
    )
    accounts["freshness"] = accounts["linked_entity_id"].map(
        lambda e: None if not nonempty(e) or pd.isna(fr.get(e, math.nan)) else float(fr[e])
    )
    miss = (
        slots[~slots["status"].isin([FILLED, KNOWN_NONE])].groupby("entity_id")["slot"].apply(list)
    )
    stale = slots[slots["fresh"].eq(False)].groupby("entity_id")["slot"].apply(list)
    accounts["missing_slots"] = accounts["linked_entity_id"].map(
        lambda e: json.dumps(
            miss.get(e, [])
            if nonempty(e)
            else ["identity", "annual_financials", "leadership_12m", "event_90d", "hierarchy"]
        )
    )
    accounts["stale_slots"] = accounts["linked_entity_id"].map(
        lambda e: json.dumps(stale.get(e, []) if nonempty(e) else [])
    )

    # Policy: cutoffs from training accounts, badges for all.
    accounts["correct"] = accounts["accepted"] & (
        accounts["pred_entity_id"] == accounts["row_id"].map(lab["true_entity_id"])
    )
    pol: Policy = fit_policy(accounts[accounts["split"] == "train"], tau)
    accounts["badge"] = [
        badge(c, a, None if p is None or pd.isna(p) else float(p), pol)
        for c, a, p in zip(
            accounts["confidence"], accounts["accepted"], accounts["probability"], strict=True
        )
    ]
    accounts["instruction"] = accounts["badge"].map(INSTRUCTIONS)
    accounts = accounts.drop(columns=["correct"])
    name_of = dict(zip(uni["entity_id"], uni["name"], strict=True))
    accounts["pred_name"] = accounts["pred_entity_id"].map(
        lambda e: name_of.get(e) if nonempty(e) else None
    )
    accounts["buying_entity_name"] = accounts["buying_entity_id"].map(
        lambda e: name_of.get(e) if nonempty(e) else None
    )
    for col in (
        "probability",
        "runner_up_probability",
        "match_weight",
        "confidence",
        "coverage",
        "freshness",
    ):
        accounts[col] = accounts[col].map(_round)

    policy = {
        "as_of": str(AS_OF),
        "seed": SEED,
        "cost_false_merge": COST_FALSE_MERGE,
        "cost_missed_match": COST_MISSED_MATCH,
        "threshold": asdict(choice),
        "key_paths": kp,
        "policy": asdict(pol),
        "is_synthetic": True,
    }
    result = PipelineResult(accounts, slots, candidates, model, policy)
    if write:
        write_outputs(result)
    return result


ACCOUNT_COLUMNS = [
    "row_id",
    "account_name",
    "website",
    "city",
    "country",
    "lei",
    "account_priority",
    "split",
    "key_path",
    "pred_entity_id",
    "pred_name",
    "probability",
    "runner_up_probability",
    "match_weight",
    "accepted",
    "linked_entity_id",
    "buying_entity_id",
    "buying_entity_name",
    "rollup_reason",
    "is_rolled_up",
    "buying_group_size",
    "coverage",
    "freshness",
    "confidence",
    "confidence_set_by",
    "badge",
    "instruction",
    "missing_slots",
    "stale_slots",
    "is_synthetic",
]


def write_outputs(res: PipelineResult) -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    res.accounts[ACCOUNT_COLUMNS].to_csv(DERIVED / ACCOUNTS_FILE, index=False)
    slots = res.slots.copy()
    for col in ("known_at", "retrieved_at", "period_end"):
        slots[col] = slots[col].map(lambda v: "" if v is None or pd.isna(v) else str(v))
    slots["age_days"] = slots["age_days"].map(_round)
    slots.assign(is_synthetic=False).to_csv(DERIVED / SLOTS_FILE, index=False)
    cand = res.candidates.copy()
    cand["match_probability"] = cand["match_probability"].map(_round)
    cand["match_weight"] = cand["match_weight"].map(_round)
    cand.assign(is_synthetic=True).to_csv(DERIVED / CANDIDATES_FILE, index=False)
    save_model(res.model, DERIVED / MODEL_FILE)
    pol = json.loads(json.dumps(res.policy, default=str))
    (DERIVED / POLICY_FILE).write_text(json.dumps(pol, indent=2, sort_keys=True) + "\n", "utf-8")


def load_accounts() -> pd.DataFrame:
    return pd.read_csv(DERIVED / ACCOUNTS_FILE, dtype={"row_id": str}, keep_default_na=True)


if __name__ == "__main__":
    r = run()
    print(r.accounts["badge"].value_counts().to_string())
