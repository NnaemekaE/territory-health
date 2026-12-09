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

import numpy as np
import pandas as pd

from territory.config import (
    AS_OF,
    COST_FALSE_MERGE,
    COST_MISSED_MATCH,
    COST_RATIOS_FOR_SENSITIVITY,
    DERIVED,
    OOF_FOLDS,
    SEED,
)
from territory.frames import nonempty, objectify
from territory.messy.generate import load_labels, load_messy, load_priority
from territory.resolve.keys import hard_key_links, key_path_probabilities
from territory.resolve.prepare import messy_features, universe_records
from territory.resolve.rollup import rollup
from territory.resolve.splink_model import (
    BLOCKING_RULE_NAMES,
    closest_variant_pairs,
    one_match_probabilities,
    predict,
    save_model,
    train,
)
from territory.resolve.threshold import choose_threshold, outcomes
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


CANDIDATE_COLUMNS = [
    "row_id",
    "rank",
    "entity_id",
    "link_probability",
    "pairwise_probability",
    "match_weight",
    "match_key",
]


def top_candidates(pred: pd.DataFrame, right: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """The best record per (row, entity), then the k best entities per row.

    pairwise_probability is Splink's score for the pair alone. link_probability is the
    probability that this entity is the row's one true match, given every candidate entity
    the row has (`one_match_probabilities`): two near-identical candidates split the belief
    instead of both looking certain."""
    ent_of = dict(zip(right["unique_id"], right["entity_id"], strict=True))
    pred = pred.assign(entity_id=pred["unique_id_r"].map(ent_of))
    best = (
        pred.sort_values(
            ["unique_id_l", "entity_id", "match_weight", "unique_id_r"],
            ascending=[True, True, False, True],
            kind="stable",
        )
        .groupby(["unique_id_l", "entity_id"], sort=False)
        .head(1)
    )
    best = best.sort_values(
        ["unique_id_l", "match_weight", "entity_id"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)
    best["link_probability"] = one_match_probabilities(best["unique_id_l"], best["match_weight"])
    best["rank"] = best.groupby("unique_id_l").cumcount() + 1
    best = best.rename(
        columns={"unique_id_l": "row_id", "match_probability": "pairwise_probability"}
    )
    return best[best["rank"] <= k][CANDIDATE_COLUMNS].reset_index(drop=True)


def fit_model(rows: pd.DataFrame, right: pd.DataFrame, truth: dict[str, str]) -> dict[str, Any]:
    """Fit the Splink model on `rows` (all of them count as training rows)."""
    fit_truth = {rid: truth[rid] for rid in rows["row_id"] if truth.get(rid)}
    pairs = closest_variant_pairs(rows, right, fit_truth)
    return train(rows.assign(_train=True), right, pairs, fit_truth)


def fold_of_rows(row_ids: list[str], labels: pd.DataFrame, k: int, seed: int) -> dict[str, int]:
    """Assign rows to k folds by buying entity, so a duplicate or a parent-child pair never
    sits on both sides of a fold boundary."""
    buyer = dict(zip(labels["row_id"], labels["true_buying_entity_id"], strict=True))
    group = {
        rid: (str(buyer[rid]) if nonempty(buyer.get(rid)) else f"none:{rid}") for rid in row_ids
    }
    keys = sorted(set(group.values()))
    rng = np.random.default_rng([seed, 11])
    fold = {keys[int(i)]: n % k for n, i in enumerate(rng.permutation(len(keys)))}
    return {rid: fold[g] for rid, g in group.items()}


def out_of_fold(
    residual_train: pd.DataFrame, right: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    """Top candidate per training row from a model that never saw that row's fold.

    The merge threshold and the badge cutoffs are chosen on these scores, not on in-sample
    scores of the final model, which fits the training rows and would look better than it is.
    Returns row_id, oof_pred_entity_id, oof_probability."""
    truth = dict(zip(labels["row_id"], labels["true_entity_id"], strict=True))
    folds = fold_of_rows(list(residual_train["row_id"]), labels, OOF_FOLDS, SEED)
    fold = residual_train["row_id"].map(folds)
    out = []
    for f in range(OOF_FOLDS):
        fit_rows, held_rows = residual_train[fold != f], residual_train[fold == f]
        if held_rows.empty:
            continue
        model = fit_model(fit_rows, right, truth)
        cands = top_candidates(predict(held_rows, right, model), right, k=1)
        got = {
            r["row_id"]: (r["entity_id"], float(r["link_probability"]))
            for r in cands.to_dict("records")
        }
        for rid in held_rows["row_id"]:
            e, p = got.get(rid, (None, None))
            out.append({"row_id": rid, "oof_pred_entity_id": e, "oof_probability": p})
    return pd.DataFrame(out, columns=["row_id", "oof_pred_entity_id", "oof_probability"])


def score_links(
    left: pd.DataFrame, right: pd.DataFrame, uni: pd.DataFrame, labels: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Hard keys, then Splink on the rest. Returns (links, candidates, model, key paths).

    links carries, for training rows only, the out-of-fold candidate and probability
    (oof_pred_entity_id, oof_probability). A hard-key link is a rule, not a fit, so its
    out-of-fold values are its own."""
    hk = hard_key_links(left, uni)
    kp = key_path_probabilities(hk, labels)
    split = dict(zip(labels["row_id"], labels["split"], strict=True))
    truth = dict(zip(labels["row_id"], labels["true_entity_id"], strict=True))

    residual = left[~left["row_id"].isin(hk["row_id"])].copy()
    residual_train = residual[residual["row_id"].map(split).eq("train")]
    model = fit_model(residual_train, right, truth)
    candidates = top_candidates(predict(residual, right, model), right)
    oof = out_of_fold(residual_train, right, labels).set_index("row_id")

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
                    "pairwise_probability": None,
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
                    "pairwise_probability": None,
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
                "probability": float(top["link_probability"]),
                "pairwise_probability": float(top["pairwise_probability"]),
                "runner_up_probability": float(c.iloc[1]["link_probability"])
                if len(c) > 1
                else None,
                "match_weight": float(top["match_weight"]),
            }
        )
    out = pd.DataFrame(links)
    oof_e, oof_p = [], []
    for r in out.to_dict("records"):
        rid = r["row_id"]
        if split.get(rid) != "train":
            oof_e.append(None)
            oof_p.append(None)
        elif rid in oof.index:
            oof_e.append(nonempty(oof.at[rid, "oof_pred_entity_id"]))
            p = oof.at[rid, "oof_probability"]
            oof_p.append(None if p is None or pd.isna(p) else float(p))
        else:  # a hard-key row
            oof_e.append(r["pred_entity_id"])
            oof_p.append(r["probability"])
    out["oof_pred_entity_id"] = pd.Series(oof_e, index=out.index, dtype=object)
    out["oof_probability"] = pd.Series(oof_p, index=out.index, dtype=float)
    return objectify(out), candidates, model, kp


def oof_frame(train_links: pd.DataFrame) -> pd.DataFrame:
    """Training links with the out-of-fold candidate and probability in the columns that
    `choose_threshold` reads (pred_entity_id, probability, true_entity_id)."""
    return pd.DataFrame(
        {
            "row_id": train_links["row_id"],
            "pred_entity_id": train_links["oof_pred_entity_id"],
            "probability": train_links["oof_probability"].astype(float),
            "true_entity_id": train_links["true_entity_id"].fillna(""),
        }
    ).reset_index(drop=True)


def policy_training_rows(train_oof: pd.DataFrame, ents: dict[str, dict], tau: float):
    """Confidence, accepted, and correct for each training row, from out-of-fold scores."""
    rows = []
    for r in train_oof.to_dict("records"):
        e = ents.get(r["pred_entity_id"]) if nonempty(r["pred_entity_id"]) else None
        p = None if pd.isna(r["probability"]) else float(r["probability"])
        c, _ = confidence(p, e, via_parent=False)
        accepted = e is not None and p is not None and p >= tau
        rows.append(
            {
                "confidence": c,
                "accepted": accepted,
                "correct": accepted and r["pred_entity_id"] == r["true_entity_id"],
            }
        )
    return pd.DataFrame(rows, columns=["confidence", "accepted", "correct"])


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

    # The threshold is chosen on out-of-fold scores of the training rows (ADR 001).
    train_oof = oof_frame(links[links["split"] == "train"])
    choice = choose_threshold(train_oof, COST_FALSE_MERGE, COST_MISSED_MATCH)
    tau = choice.threshold
    # The same choice at other cost ratios, for the sensitivity table. Held-out outcomes are
    # computed later from the committed accounts (territory.evaluate).
    sensitivity = [
        asdict(choose_threshold(train_oof, ratio, COST_MISSED_MATCH))
        for ratio in COST_RATIOS_FOR_SENSITIVITY
    ]
    # For comparison only: the break-even threshold with no empirical adjustment.
    be_fm, be_mm = outcomes(train_oof, choice.theoretical)
    break_even_rule = {
        "threshold": choice.theoretical,
        "false_merges": be_fm,
        "missed_matches": be_mm,
        "cost": COST_FALSE_MERGE * be_fm + COST_MISSED_MATCH * be_mm,
    }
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

    # Policy: cutoffs from out-of-fold training scores, badges for all rows.
    pol: Policy = fit_policy(policy_training_rows(train_oof, ents, tau), tau)
    accounts["badge"] = [
        badge(c, a, None if p is None or pd.isna(p) else float(p), pol)
        for c, a, p in zip(
            accounts["confidence"], accounts["accepted"], accounts["probability"], strict=True
        )
    ]
    accounts["instruction"] = accounts["badge"].map(INSTRUCTIONS)
    name_of = dict(zip(uni["entity_id"], uni["name"], strict=True))
    accounts["pred_name"] = accounts["pred_entity_id"].map(
        lambda e: name_of.get(e) if nonempty(e) else None
    )
    accounts["buying_entity_name"] = accounts["buying_entity_id"].map(
        lambda e: name_of.get(e) if nonempty(e) else None
    )
    for col in (
        "probability",
        "pairwise_probability",
        "runner_up_probability",
        "match_weight",
        "oof_probability",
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
        "out_of_fold_folds": OOF_FOLDS,
        "threshold": asdict(choice),
        "threshold_sensitivity": sensitivity,
        "break_even_comparison": break_even_rule,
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
    "pairwise_probability",
    "runner_up_probability",
    "match_weight",
    "oof_pred_entity_id",
    "oof_probability",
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
    for col in ("link_probability", "pairwise_probability", "match_weight"):
        cand[col] = cand[col].map(_round)
    cand.assign(is_synthetic=True).to_csv(DERIVED / CANDIDATES_FILE, index=False)
    save_model(res.model, DERIVED / MODEL_FILE)
    pol = json.loads(json.dumps(res.policy, default=str))
    (DERIVED / POLICY_FILE).write_text(json.dumps(pol, indent=2, sort_keys=True) + "\n", "utf-8")


def load_accounts() -> pd.DataFrame:
    return pd.read_csv(DERIVED / ACCOUNTS_FILE, dtype={"row_id": str}, keep_default_na=True)


if __name__ == "__main__":
    r = run()
    print(r.accounts["badge"].value_counts().to_string())
