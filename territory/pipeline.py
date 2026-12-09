"""Resolve, roll up, and score the territory (offline; `make pipeline`).

Fit, then score:

1. Fit on the `train` rows of the main SYNTHETIC list: the matcher, the hard-key link
   probabilities, the merge threshold, and the badge cutoffs. The threshold and the cutoffs
   are chosen on out-of-fold scores, never on in-sample ones.
2. Score every row of the main list (train and development) with those artifacts.
3. Score the evaluation list with the same artifacts, through the same code path a user's own
   list takes (`score_list`). This module never reads the evaluation labels; only
   territory.evaluate does, after the fact. A second run scores the evaluation list with the
   city column blanked, as a sensitivity check.

Writes data/derived (links, accounts, slots, the model, the policy, the evaluation accounts).
Everything is deterministic for a fixed seed. Link probabilities are rounded to 6 decimals
where they are made, so every choice made from them is the same on every platform.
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
    DEFAULT_PRIORITY,
    DERIVED,
    OOF_FOLDS,
    SEED,
    SLOTS,
)
from territory.frames import nonempty, objectify
from territory.messy.generate import (
    TRAIN,
    load_evaluation_messy,
    load_labels,
    load_messy,
    load_priority,
)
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
from territory.resolve.threshold import choose_threshold, empirical_minimum
from territory.resolve.twins import canonical_labels, canonical_map
from territory.scores.confidence import confidence
from territory.scores.coverage import coverage
from territory.scores.freshness import add_freshness, freshness
from territory.scores.policy import (
    HIGH,
    INSTRUCTIONS,
    MEDIUM,
    NOT_FOUND,
    Policy,
    badge,
    fit_policy,
)
from territory.scores.slots import (
    FILLED,
    KNOWN_NONE,
    PublicFacts,
    load_public_facts,
    slot_table,
)
from territory.universe.unify import load_universe

ACCOUNTS_FILE = "accounts_SYNTHETIC.csv"
SLOTS_FILE = "entity_slots.csv"  # real public facts about linked entities
CANDIDATES_FILE = "candidates_SYNTHETIC.csv"
EVAL_ACCOUNTS_FILE = "evaluation_accounts_SYNTHETIC.csv"
EVAL_NO_CITY_FILE = "evaluation_accounts_no_city_SYNTHETIC.csv"
# Both are fit on the SYNTHETIC labels.
MODEL_FILE = "splink_model_SYNTHETIC.json"
POLICY_FILE = "policy_SYNTHETIC.json"
PROB_DECIMALS = 6


@dataclass
class PipelineResult:
    accounts: pd.DataFrame
    slots: pd.DataFrame
    candidates: pd.DataFrame
    model: dict[str, Any]
    policy: dict[str, Any]
    evaluation: pd.DataFrame | None = None
    evaluation_no_city: pd.DataFrame | None = None


def _round(x: float | None, nd: int = PROB_DECIMALS) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


def _float(p: Any) -> float | None:
    return None if p is None or pd.isna(p) else float(p)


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
    instead of both looking certain. Both are rounded to PROB_DECIMALS here, so every later
    choice reads the numbers the CSVs store, on any platform."""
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
    best["link_probability"] = one_match_probabilities(
        best["unique_id_l"], best["match_weight"]
    ).round(PROB_DECIMALS)
    best["match_probability"] = best["match_probability"].round(PROB_DECIMALS)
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
    residual_train: pd.DataFrame,
    right: pd.DataFrame,
    labels: pd.DataFrame,
    folds: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Top candidate per training row from a model that never saw that row's fold.

    The merge threshold and the badge cutoffs are chosen on these scores, not on in-sample
    scores of the final model, which fits the training rows and would look better than it is.
    Returns row_id, oof_pred_entity_id, oof_probability."""
    truth = dict(zip(labels["row_id"], labels["true_entity_id"], strict=True))
    if folds is None:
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


LINK_COLUMNS = [
    "row_id",
    "key_path",
    "pred_entity_id",
    "probability",
    "pairwise_probability",
    "runner_up_probability",
    "match_weight",
]


def link_rows(
    left: pd.DataFrame,
    right: pd.DataFrame,
    uni: pd.DataFrame,
    model: dict[str, Any],
    kp: dict[str, Any],
    hk: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hard keys first (probability from the key path), then the model on the rest.

    Returns (links, candidates): one link per row of `left`."""
    hk = hard_key_links(left, uni) if hk is None else hk
    residual = left[~left["row_id"].isin(hk["row_id"])]
    if len(residual):
        candidates = top_candidates(predict(residual, right, model), right)
    else:
        candidates = pd.DataFrame(columns=CANDIDATE_COLUMNS)
    hard = {r["row_id"]: r for r in hk.to_dict("records")}
    by_row = {rid: g for rid, g in candidates.groupby("row_id", sort=False)}
    links = []
    for rid in left["row_id"]:
        base = {
            "row_id": rid,
            "pairwise_probability": None,
            "runner_up_probability": None,
            "match_weight": None,
        }
        if rid in hard:
            path = hard[rid]["key_path"]
            links.append(
                {
                    **base,
                    "key_path": path,
                    "pred_entity_id": hard[rid]["entity_id"],
                    "probability": _round(kp[path]["probability"]),
                }
            )
            continue
        c = by_row.get(rid)
        if c is None or not len(c):
            links.append(
                {
                    **base,
                    "key_path": "none: no candidate in any block",
                    "pred_entity_id": None,
                    "probability": None,
                }
            )
            continue
        top = c.iloc[0]
        links.append(
            {
                **base,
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
    return objectify(pd.DataFrame(links, columns=LINK_COLUMNS)), candidates


def score_links(
    left: pd.DataFrame, right: pd.DataFrame, uni: pd.DataFrame, labels: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Fit on the training rows, then link every row. Returns (links, candidates, model, key
    paths).

    links carries, for training rows only, the out-of-fold candidate and probability
    (oof_pred_entity_id, oof_probability). For a hard-key training row, the out-of-fold
    probability is its key path's precision on the training rows of the other folds."""
    hk = hard_key_links(left, uni)
    kp = key_path_probabilities(hk, labels)
    kp = {k: {**v, "probability": _round(v["probability"])} for k, v in kp.items()}
    split = dict(zip(labels["row_id"], labels["split"], strict=True))
    truth = dict(zip(labels["row_id"], labels["true_entity_id"], strict=True))
    train_ids = [rid for rid in left["row_id"] if split.get(rid) == TRAIN]
    folds = fold_of_rows(train_ids, labels, OOF_FOLDS, SEED)

    residual = left[~left["row_id"].isin(hk["row_id"])]
    residual_train = residual[residual["row_id"].map(split).eq(TRAIN)]
    model = fit_model(residual_train, right, truth)
    out, candidates = link_rows(left, right, uni, model, kp, hk)
    oof = out_of_fold(residual_train, right, labels, folds).set_index("row_id")
    hk_train = hk[hk["row_id"].isin(train_ids)]
    kp_fold = {
        f: key_path_probabilities(hk_train[hk_train["row_id"].map(folds) != f], labels)
        for f in range(OOF_FOLDS)
    }

    oof_e, oof_p = [], []
    for r in out.to_dict("records"):
        rid = r["row_id"]
        if split.get(rid) != TRAIN:
            oof_e.append(None)
            oof_p.append(None)
        elif rid in oof.index:
            oof_e.append(nonempty(oof.at[rid, "oof_pred_entity_id"]))
            oof_p.append(_float(oof.at[rid, "oof_probability"]))
        else:  # a hard-key row: its key path's precision on the other folds
            oof_e.append(r["pred_entity_id"])
            oof_p.append(_round(kp_fold[folds[rid]][r["key_path"]]["probability"]))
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
        p = _float(r["probability"])
        c, _ = confidence(p, e)
        accepted = e is not None and p is not None and p >= tau
        rows.append(
            {
                "confidence": c,
                "accepted": accepted,
                "correct": accepted and r["pred_entity_id"] == r["true_entity_id"],
            }
        )
    return pd.DataFrame(rows, columns=["confidence", "accepted", "correct"])


KEY_WORDS = {"hard:lei": "typed LEI", "hard:domain": "typed website", "hard:ticker": "typed ticker"}


def badge_reason(a: dict[str, Any], tau: float, kp: dict[str, Any]) -> str:
    """Why this account got its badge, in plain words."""
    p = _float(a.get("probability"))
    path = str(a.get("key_path") or "")
    if a["badge"] == NOT_FOUND:
        return "no candidate company found" if p is None else f"best candidate only {p:.2f}"
    if path.startswith("hard:"):
        basis = f"{KEY_WORDS[path]} matched one company"
    else:
        typed = [f for f in ("website", "city", "country") if nonempty(a.get(f))]
        basis = "name match, " + (" and ".join(typed) + " typed" if typed else "nothing else typed")
    c = float(a["confidence"])
    if a["badge"] == HIGH:
        return f"{basis}; confidence {c:.2f}"
    if a["badge"] == MEDIUM:
        if str(a.get("confidence_set_by", "")).startswith("identity source"):
            return f"{basis}; the identity source caps confidence at {c:.2f}"
        if path.startswith("hard:"):
            k = kp[path]
            return f"{basis}; this key was right {k['correct']} of {k['n']} times in training"
        return f"{basis}; link probability {c:.2f}"
    if a.get("accepted"):
        return f"{basis}; confidence {c:.2f} is below Medium"
    return f"{basis}; link probability {p:.2f} is below the merge threshold {tau:.2f}"


def score_accounts(
    messy: pd.DataFrame,
    links: pd.DataFrame,
    priority: pd.DataFrame | None,
    uni: pd.DataFrame,
    pf: PublicFacts,
    tau: float,
    pol: Policy,
    kp: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accept links at the threshold, roll up, compute the three scores, assign badges.

    Returns (accounts, slots). The same for the main list, the evaluation list, and a user's
    own list."""
    links = links.copy()
    has_pred = links["pred_entity_id"].notna()
    links["accepted"] = has_pred & (links["probability"].astype(float).fillna(-1) >= tau)
    links["linked_entity_id"] = pd.Series(
        [e if a else None for e, a in zip(links["pred_entity_id"], links["accepted"], strict=True)],
        index=links.index,
        dtype=object,
    )
    base = messy.copy()
    if priority is not None:
        base = base.merge(priority, on="row_id", how="left")
    if "account_priority" not in base:
        base["account_priority"] = DEFAULT_PRIORITY
    base["account_priority"] = base["account_priority"].fillna(DEFAULT_PRIORITY).astype(int)
    accounts = objectify(base.merge(links, on="row_id"))
    rolled, _ = rollup(accounts[["row_id", "account_name", "linked_entity_id"]], uni)
    accounts = objectify(
        accounts.merge(
            rolled[
                ["row_id", "buying_entity_id", "rollup_reason", "is_rolled_up", "buying_group_size"]
            ],
            on="row_id",
        )
    )

    linked = sorted({e for e in accounts["linked_entity_id"] if nonempty(e)})
    if linked:
        slots = add_freshness(slot_table(linked, pf), uni, AS_OF)
        cov, fr = coverage(slots), freshness(slots)
        uncovered = slots[~slots["status"].isin([FILLED, KNOWN_NONE])]
        miss = uncovered.groupby("entity_id")["slot"].apply(list)
        stale = slots[slots["fresh"].eq(False)].groupby("entity_id")["slot"].apply(list)
    else:
        slots = pd.DataFrame(columns=["entity_id", "slot", "status", "fresh"])
        cov = fr = miss = stale = pd.Series(dtype=object)
    ents = {r["entity_id"]: r for r in uni.to_dict("records")}

    conf, why = [], []
    for r in accounts.to_dict("records"):
        e = ents.get(r["pred_entity_id"]) if nonempty(r["pred_entity_id"]) else None
        c, w = confidence(_float(r["probability"]), e)
        conf.append(c)
        why.append(w)
    accounts["confidence"] = [_round(c) for c in conf]
    accounts["confidence_set_by"] = why
    accounts["coverage"] = accounts["linked_entity_id"].map(
        lambda e: float(cov.get(e, 0.0)) if nonempty(e) else 0.0
    )
    accounts["freshness"] = accounts["linked_entity_id"].map(
        lambda e: _float(fr.get(e)) if nonempty(e) else None
    )
    accounts["missing_slots"] = accounts["linked_entity_id"].map(
        lambda e: json.dumps(miss.get(e, []) if nonempty(e) else list(SLOTS))
    )
    accounts["stale_slots"] = accounts["linked_entity_id"].map(
        lambda e: json.dumps(stale.get(e, []) if nonempty(e) else [])
    )
    accounts["badge"] = [
        badge(c, a, _float(p), pol)
        for c, a, p in zip(
            accounts["confidence"], accounts["accepted"], accounts["probability"], strict=True
        )
    ]
    accounts["instruction"] = accounts["badge"].map(INSTRUCTIONS)
    accounts["badge_reason"] = [badge_reason(a, tau, kp) for a in accounts.to_dict("records")]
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
        "coverage",
        "freshness",
    ):
        if col in accounts:
            accounts[col] = accounts[col].map(_round)
    return accounts, slots


def score_list(
    messy: pd.DataFrame,
    priority: pd.DataFrame | None,
    uni: pd.DataFrame,
    right: pd.DataFrame,
    model: dict[str, Any],
    kp: dict[str, Any],
    tau: float,
    pol: Policy,
    pf: PublicFacts,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve and score a list with fitted artifacts and no labels.

    Returns (accounts, slots, candidates)."""
    left = messy_features(messy)
    links, candidates = link_rows(left, right, uni, model, kp)
    accounts, slots = score_accounts(messy, links, priority, uni, pf, tau, pol, kp)
    return accounts, slots, candidates


def run(priority_path: Path | None = None, write: bool = True) -> PipelineResult:
    uni = load_universe()
    cmap = canonical_map(uni)
    messy = load_messy()
    labels = canonical_labels(load_labels(), cmap)
    priority = load_priority(priority_path)
    left = messy_features(messy)
    right = universe_records(uni)

    links, candidates, model, kp = score_links(left, right, uni, labels)
    lab = labels.set_index("row_id")
    links["true_entity_id"] = links["row_id"].map(lab["true_entity_id"])
    links["split"] = links["row_id"].map(lab["split"])

    # The threshold is chosen on out-of-fold scores of the training rows (ADR 001).
    train_oof = oof_frame(links[links["split"] == TRAIN])
    choice = choose_threshold(train_oof, COST_FALSE_MERGE, COST_MISSED_MATCH)
    tau = choice.threshold
    # The same rule at other cost ratios, for the sensitivity table, and the bare cost minimum
    # without the evidence test, for comparison only. Outcomes on the evaluation list are
    # computed later from the committed accounts (territory.evaluate).
    sensitivity = [
        asdict(choose_threshold(train_oof, ratio, COST_MISSED_MATCH))
        for ratio in COST_RATIOS_FOR_SENSITIVITY
    ]
    sensitivity_previous = [
        asdict(empirical_minimum(train_oof, ratio, COST_MISSED_MATCH))
        for ratio in COST_RATIOS_FOR_SENSITIVITY
    ]

    ents = {r["entity_id"]: r for r in uni.to_dict("records")}
    pol: Policy = fit_policy(policy_training_rows(train_oof, ents, tau), tau)
    pf = load_public_facts(uni, AS_OF)
    accounts, slots = score_accounts(
        messy, links.drop(columns=["true_entity_id"]), priority, uni, pf, tau, pol, kp
    )

    policy = {
        "as_of": str(AS_OF),
        "seed": SEED,
        "cost_false_merge": COST_FALSE_MERGE,
        "cost_missed_match": COST_MISSED_MATCH,
        "out_of_fold_folds": OOF_FOLDS,
        "threshold": asdict(choice),
        "threshold_sensitivity": sensitivity,
        "previous_rule_sensitivity": sensitivity_previous,
        "key_paths": kp,
        "policy": asdict(pol),
        "is_synthetic": True,
    }

    # The evaluation list, scored only now that every fitted choice is fixed, through the
    # path a user's own list takes. Its labels are never read here.
    ev = load_evaluation_messy()
    evaluation, _, _ = score_list(ev, None, uni, right, model, kp, tau, pol, pf)
    no_city, _, _ = score_list(ev.assign(city=""), None, uni, right, model, kp, tau, pol, pf)

    result = PipelineResult(accounts, slots, candidates, model, policy, evaluation, no_city)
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
    "badge_reason",
    "instruction",
    "missing_slots",
    "stale_slots",
    "is_synthetic",
]
# A list scored with fitted artifacts has no split and no out-of-fold scores.
LIST_COLUMNS = [
    c for c in ACCOUNT_COLUMNS if c not in ("split", "oof_pred_entity_id", "oof_probability")
]


def slots_csv(slots: pd.DataFrame) -> pd.DataFrame:
    out = slots.copy()
    for col in ("known_at", "retrieved_at", "period_end"):
        if col in out:
            out[col] = out[col].map(lambda v: "" if v is None or pd.isna(v) else str(v))
    if "age_days" in out:
        out["age_days"] = out["age_days"].map(_round)
    return out


def write_outputs(res: PipelineResult) -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    res.accounts[ACCOUNT_COLUMNS].to_csv(DERIVED / ACCOUNTS_FILE, index=False)
    slots_csv(res.slots).assign(is_synthetic=False).to_csv(DERIVED / SLOTS_FILE, index=False)
    cand = res.candidates.copy()
    for col in ("link_probability", "pairwise_probability", "match_weight"):
        cand[col] = cand[col].map(_round)
    cand.assign(is_synthetic=True).to_csv(DERIVED / CANDIDATES_FILE, index=False)
    save_model(res.model, DERIVED / MODEL_FILE)
    pol = json.loads(json.dumps(res.policy, default=str))
    (DERIVED / POLICY_FILE).write_text(json.dumps(pol, indent=2, sort_keys=True) + "\n", "utf-8")
    if res.evaluation is not None:
        res.evaluation[LIST_COLUMNS].to_csv(DERIVED / EVAL_ACCOUNTS_FILE, index=False)
    if res.evaluation_no_city is not None:
        res.evaluation_no_city[LIST_COLUMNS].to_csv(DERIVED / EVAL_NO_CITY_FILE, index=False)


def load_accounts(name: str = ACCOUNTS_FILE) -> pd.DataFrame:
    return pd.read_csv(DERIVED / name, dtype={"row_id": str}, keep_default_na=True)


if __name__ == "__main__":
    r = run()
    print(r.accounts["badge"].value_counts().to_string())
