"""Fellegi-Sunter matching with Splink (MIT) on DuckDB, for rows no hard key resolved.

- Comparisons: name (exact, Jaro-Winkler at 0.95 and 0.88, two or one shared tokens, then
  same initials of 2+ letters, which is how an abbreviation such as "TI" matches), country,
  and city. Initials are a level of the name comparison, not a comparison of their own: a
  separate one would count the same evidence twice whenever the names already agree.
- Blocking: same first name token, same typo-tolerant skeleton of the first token, same
  initials of 2+ letters, or same second token.
- Parameters are counted on the training split's known-by-construction labels (supervised
  Fellegi-Sunter). No development or evaluation label is used.
  - m: one labelled pair per training row, the row and the name variant of its true entity
    closest to the typed name (`closest_variant_pairs`), because prediction also keeps the
    best variant per entity.
  - u: every (training row, universe record) pair whose record belongs to another entity.
    Splink's random sampling would count a row's own true match as a non-match, which
    inflates u for exact name agreement; with labels that is avoidable.
  - Each level gets SMOOTHING pseudo-counts, so a level no pair fell into (for example a
    country mismatch among true matches) gets a small probability, not zero.
  - Prior: labelled match pairs divided by all pairs counted.
- Splink computes the comparison vectors, applies the blocking rules, and scores the pairs.
- `one_match_probabilities` then turns the pairwise scores of a row's candidate entities into
  one probability each, on the assumption that at most one of them is the true match.

Levels are assigned with the model's own SQL conditions, so the counts and Splink's scoring
use exactly the same definitions. DuckDB runs with one thread so results are byte-identical
across runs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import splink.comparison_level_library as cll
import splink.comparison_library as cl
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

from territory.config import M_SMOOTHING

MATCH_COLUMNS = [
    "unique_id",
    "name_norm",
    "name_tokens",
    "first_token",
    "second_token",
    "skeleton",
    "initials",
    "country",
    "city",
]
BLOCKING_RULE_NAMES = (
    "same first name token",
    "same first-token skeleton",
    "same initials",
    "same second name token",
)
SMOOTHING = M_SMOOTHING


def settings(prior: float) -> SettingsCreator:
    name = cl.CustomComparison(
        output_column_name="name",
        comparison_levels=[
            cll.NullLevel("name_norm"),
            cll.ExactMatchLevel("name_norm"),
            cll.JaroWinklerLevel("name_norm", 0.95),
            cll.JaroWinklerLevel("name_norm", 0.88),
            cll.ArrayIntersectLevel("name_tokens", 2),
            cll.ArrayIntersectLevel("name_tokens", 1),
            cll.CustomLevel(
                '"initials_l" = "initials_r" AND length("initials_l") >= 2',
                "same initials (2+), names differ",
            ),
            cll.ElseLevel(),
        ],
    )
    return SettingsCreator(
        link_type="link_only",
        unique_id_column_name="unique_id",
        probability_two_random_records_match=prior,
        comparisons=[
            name,
            cl.ExactMatch("country"),
            cl.LevenshteinAtThresholds("city", [2]),
        ],
        blocking_rules_to_generate_predictions=[
            block_on("first_token"),
            block_on("skeleton"),
            "l.initials = r.initials AND length(l.initials) >= 2",
            block_on("second_token"),
        ],
        retain_intermediate_calculation_columns=False,
        retain_matching_columns=False,
    )


def _db() -> DuckDBAPI:
    return DuckDBAPI(connection=_con())


def _con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET threads TO 1")
    return con


def _quiet() -> None:
    logging.getLogger("splink").setLevel(logging.ERROR)


def closest_variant_pairs(
    left: pd.DataFrame, right: pd.DataFrame, truth: dict[str, str]
) -> pd.DataFrame:
    """One labelled pair per row that has a true entity: the row and the true entity's name
    variant with the highest Jaro-Winkler similarity to the typed name. Ties go to the lowest
    record id.

    left: unique_id, name_norm. right: unique_id, entity_id, name_norm. truth: row id to
    true entity id (training rows only)."""
    cols = ["unique_id_l", "unique_id_r"]
    lrows = [
        (uid, truth[uid], name or "")
        for uid, name in zip(left["unique_id"], left["name_norm"], strict=True)
        if truth.get(uid)
    ]
    if not lrows:
        return pd.DataFrame(columns=cols)
    lf = pd.DataFrame(lrows, columns=["unique_id_l", "entity_id", "name_l"])
    rf = right[["unique_id", "entity_id", "name_norm"]].rename(
        columns={"unique_id": "unique_id_r", "name_norm": "name_r"}
    )
    joined = lf.merge(rf, on="entity_id").reset_index(drop=True)
    if joined.empty:
        return pd.DataFrame(columns=cols)
    joined["k"] = range(len(joined))
    con = _con()
    con.register("j", joined[["k", "name_l", "name_r"]])
    sims = con.execute(
        "SELECT jaro_winkler_similarity(name_l, coalesce(name_r, '')) AS s FROM j ORDER BY k"
    ).df()["s"]
    con.close()
    joined["sim"] = sims.to_numpy()
    best = joined.sort_values(
        ["unique_id_l", "sim", "unique_id_r"], ascending=[True, False, True], kind="stable"
    ).drop_duplicates("unique_id_l", keep="first")
    return best[cols].reset_index(drop=True)


def _level_case(comp: dict[str, Any]) -> str:
    """The comparison as one CASE expression: -1 for the null level, else the level index."""
    whens, else_idx = [], -1
    for i, lv in enumerate(comp["comparison_levels"]):
        cond = lv["sql_condition"]
        if lv.get("is_null_level"):
            whens.append(f"WHEN {cond} THEN -1")
        elif cond.strip().upper() == "ELSE":
            else_idx = i
        else:
            whens.append(f"WHEN {cond} THEN {i}")
    return f"CASE {' '.join(whens)} ELSE {else_idx} END"


def _counts(con: duckdb.DuckDBPyConnection, model: dict[str, Any], from_sql: str) -> list[dict]:
    out = []
    for comp in model["comparisons"]:
        sql = f"SELECT {_level_case(comp)} AS g, count(*) {from_sql} GROUP BY g"
        got = dict(con.execute(sql).fetchall())
        out.append(
            {
                "comparison": comp["output_column_name"],
                "null": int(got.get(-1, 0)),
                "levels": [
                    {"label": lv["label_for_charts"], "count": int(got.get(i, 0))}
                    for i, lv in enumerate(comp["comparison_levels"])
                    if not lv.get("is_null_level")
                ],
            }
        )
    return out


def level_counts(
    model: dict[str, Any],
    left: pd.DataFrame,
    right: pd.DataFrame,
    match_pairs: pd.DataFrame,
    truth: dict[str, str],
) -> tuple[list[dict], list[dict], int, int]:
    """Level counts among labelled matches and among all non-matching pairs.

    left: training rows. right: universe records (with entity_id). match_pairs: unique_id_l,
    unique_id_r. truth: row id to true entity id (rows absent from it have no true match, so
    every record is a non-match for them). Returns (m counts, u counts, matches, non-matches).
    """
    con = _con()
    con.register("lf", left[MATCH_COLUMNS].add_suffix("_l"))
    con.register("rf", right[[*MATCH_COLUMNS, "entity_id"]].add_suffix("_r"))
    con.register("mp", match_pairs[["unique_id_l", "unique_id_r"]])
    con.register(
        "truth",
        pd.DataFrame(sorted(truth.items()), columns=["unique_id_l", "true_entity_id"]),
    )
    m_from = "FROM mp JOIN lf USING (unique_id_l) JOIN rf USING (unique_id_r)"
    u_from = (
        "FROM lf LEFT JOIN truth USING (unique_id_l) CROSS JOIN rf "
        "WHERE truth.true_entity_id IS NULL OR rf.entity_id_r <> truth.true_entity_id"
    )
    m_counts = _counts(con, model, m_from)
    u_counts = _counts(con, model, u_from)
    n_m = int(con.execute(f"SELECT count(*) {m_from}").fetchone()[0])
    n_u = int(con.execute(f"SELECT count(*) {u_from}").fetchone()[0])
    con.close()
    return m_counts, u_counts, n_m, n_u


def set_probabilities(
    model: dict[str, Any], m_counts: list[dict], u_counts: list[dict], alpha: float
) -> None:
    """p = (count + alpha) / (pairs + alpha x levels), over the non-null levels, for m and u."""
    for comp, mc, uc in zip(model["comparisons"], m_counts, u_counts, strict=True):
        levels = [lv for lv in comp["comparison_levels"] if not lv.get("is_null_level")]
        nm = sum(c["count"] for c in mc["levels"])
        nu = sum(c["count"] for c in uc["levels"])
        for lv, cm, cu in zip(levels, mc["levels"], uc["levels"], strict=True):
            lv["m_probability"] = (cm["count"] + alpha) / (nm + alpha * len(levels))
            lv["u_probability"] = (cu["count"] + alpha) / (nu + alpha * len(levels))


def train(
    left: pd.DataFrame, right: pd.DataFrame, match_pairs: pd.DataFrame, truth: dict[str, str]
) -> dict[str, Any]:
    """Fit the model on training rows.

    left: residual rows with a boolean `_train` column (only training rows are counted).
    match_pairs: unique_id_l, unique_id_r, one pair per labelled training row. truth: training
    row id to true entity id."""
    _quiet()
    train_left = left[left["_train"]]
    db = _db()
    lsdf = db.register(left[MATCH_COLUMNS], dataset_display_name="messy")
    rsdf = db.register(right[MATCH_COLUMNS], dataset_display_name="universe")
    linker = Linker([lsdf, rsdf], settings(0.5), log_level=None)
    model = linker.misc.save_model_to_json()
    m_counts, u_counts, n_m, n_u = level_counts(model, train_left, right, match_pairs, truth)
    set_probabilities(model, m_counts, u_counts, SMOOTHING)
    prior = max(n_m, 1) / max(n_m + n_u, 1)
    model["probability_two_random_records_match"] = prior
    model["_territory_meta"] = {
        "method": "supervised Fellegi-Sunter: m and u counted on training labels",
        "prior": prior,
        "train_rows": int(len(train_left)),
        "train_rows_with_labels": int(match_pairs["unique_id_l"].nunique()),
        "match_pairs": n_m,
        "non_match_pairs": n_u,
        "smoothing_pseudo_count": SMOOTHING,
        "m_level_counts": m_counts,
        "u_level_counts": u_counts,
        "is_synthetic": True,  # counted on SYNTHETIC label pairs
    }
    return model


def predict(left: pd.DataFrame, right: pd.DataFrame, model: dict[str, Any]) -> pd.DataFrame:
    """Scored candidate pairs: unique_id_l, unique_id_r, match_probability, match_weight,
    match_key (index into BLOCKING_RULE_NAMES)."""
    _quiet()
    db = _db()
    lsdf = db.register(left[MATCH_COLUMNS], dataset_display_name="messy")
    rsdf = db.register(right[MATCH_COLUMNS], dataset_display_name="universe")
    settings_dict = {k: v for k, v in model.items() if not k.startswith("_territory")}
    linker = Linker([lsdf, rsdf], settings_dict, log_level=None)
    pred = linker.inference.predict(threshold_match_probability=1e-6, warning_mode="never")
    df = pred.as_pandas_dataframe()
    # Splink orders the pair by source dataset name; make "messy" always the left side.
    flip = df["source_dataset_l"] != "messy"
    out = pd.DataFrame(
        {
            "unique_id_l": df["unique_id_l"].where(~flip, df["unique_id_r"]),
            "unique_id_r": df["unique_id_r"].where(~flip, df["unique_id_l"]),
            "match_probability": df["match_probability"].astype(float),
            "match_weight": df["match_weight"].astype(float),
            "match_key": df["match_key"].astype(int),
        }
    )
    return out.sort_values(
        ["unique_id_l", "match_probability", "unique_id_r"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)


def one_match_probabilities(groups: pd.Series, match_weight: pd.Series) -> pd.Series:
    """P(candidate i is the row's true match), assuming at most one candidate entity is.

    Splink's match_weight w is the log2 posterior odds of a pair on its own. With odds
    o_i = 2^w_i for every candidate entity of a row, the probability that candidate i is the
    match and no other is o_i / (1 + sum of o_j). One candidate alone keeps its pairwise
    probability; two near-certain candidates get about one half each. Computed in log space,
    so very large weights do not overflow."""
    w = match_weight.astype(float).to_numpy()
    out = np.empty_like(w)
    for idx in pd.Series(range(len(w)), index=groups.to_numpy()).groupby(level=0).indices.values():
        ws = w[idx]
        top = max(0.0, float(ws.max()))
        log_den = top + np.log2(2.0**-top + np.sum(2.0 ** (ws - top)))
        out[idx] = 2.0 ** (ws - log_den)
    return pd.Series(out, index=match_weight.index)


def save_model(model: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in model.items() if k != "linker_uid"}
    path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", "utf-8")


def load_model(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))
