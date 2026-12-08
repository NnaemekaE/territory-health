"""Fellegi-Sunter matching with Splink (MIT) on DuckDB, for rows no hard key resolved.

- Comparisons: normalized name (exact, Jaro-Winkler at 0.95 and 0.88, shared tokens),
  initials (2+ letters), country, and city.
- Blocking: same first name token, same typo-tolerant skeleton of the first token, same
  initials of 2+ letters, or same second token.
- u probabilities: Splink's random sampling of non-matching pairs (seeded).
- m probabilities: from the training split's known-by-construction labels (every name
  variant of the true entity is a labelled pair). No held-out label is used for training.
- Prior: the share of training pairs that are true matches.

DuckDB runs with one thread so results are byte-identical across runs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import splink.comparison_level_library as cll
import splink.comparison_library as cl
from splink import DuckDBAPI, Linker, SettingsCreator, block_on

from territory.config import SEED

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
            cll.ElseLevel(),
        ],
    )
    inits = cl.CustomComparison(
        output_column_name="initials",
        comparison_levels=[
            cll.NullLevel("initials"),
            cll.CustomLevel(
                "initials_l = initials_r AND length(initials_l) >= 2", "same initials (2+)"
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
            inits,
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
    con = duckdb.connect(":memory:")
    con.execute("SET threads TO 1")
    return DuckDBAPI(connection=con)


def _quiet() -> None:
    logging.getLogger("splink").setLevel(logging.ERROR)


def train(left: pd.DataFrame, right: pd.DataFrame, train_pairs: pd.DataFrame) -> dict[str, Any]:
    """Fit the model. train_pairs: unique_id_l (row ids), unique_id_r (universe record ids)."""
    _quiet()
    n_left = int(train_pairs["unique_id_l"].nunique()) if len(train_pairs) else 0
    n_train_rows = int(left["_train"].sum())
    prior = max(len(train_pairs), 1) / max(n_train_rows * len(right), 1)
    db = _db()
    lsdf = db.register(left[MATCH_COLUMNS], dataset_display_name="messy")
    rsdf = db.register(right[MATCH_COLUMNS], dataset_display_name="universe")
    linker = Linker([lsdf, rsdf], settings(prior), log_level=None)
    linker.training.estimate_u_using_random_sampling(max_pairs=2e6, seed=SEED)
    labels = train_pairs.assign(source_dataset_l="messy", source_dataset_r="universe")[
        ["source_dataset_l", "unique_id_l", "source_dataset_r", "unique_id_r"]
    ]
    linker.table_management.register_table(labels, "train_labels", overwrite=True)
    linker.training.estimate_m_from_pairwise_labels("train_labels")
    model = linker.misc.save_model_to_json()
    model["_territory_meta"] = {
        "prior": prior,
        "train_rows_with_labels": n_left,
        "train_rows": n_train_rows,
        "is_synthetic": True,  # m probabilities are estimated from SYNTHETIC label pairs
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


def save_model(model: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in model.items() if k != "linker_uid"}
    path.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", "utf-8")


def load_model(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))
