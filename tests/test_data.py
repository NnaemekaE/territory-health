"""The committed data: the SYNTHETIC list, its labels, the universe, and the manifest."""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from territory.config import (
    DIFFICULTY_CLASSES,
    EVALUATION_ROWS_PER_CLASS,
    PUBLIC,
    ROWS_PER_CLASS,
    SEED,
    SYNTH,
)
from territory.frames import objectify
from territory.messy.generate import (
    DEVELOPMENT,
    EVAL_LABELS_FILE,
    EVAL_MESSY_FILE,
    EVALUATION,
    LABEL_ORIGIN,
    LABELS_FILE,
    MESSY_COLUMNS,
    MESSY_FILE,
    PRIORITY_FILE,
    TRAIN,
    generate,
    generate_evaluation,
    load_evaluation_labels,
    load_evaluation_messy,
    load_labels,
    load_messy,
    recent_annual_filers,
)
from territory.text import is_blocked_name
from territory.universe.build import NO_MATCH_FILE
from territory.universe.unify import build_universe, load_public, load_universe


def test_messy_list_shape() -> None:
    messy = load_messy()
    assert list(messy.columns) == MESSY_COLUMNS
    assert len(messy) == len(DIFFICULTY_CLASSES) * ROWS_PER_CLASS == 200
    assert messy["row_id"].is_unique
    assert (messy["is_synthetic"] == "True").all()
    assert (messy["account_name"].str.len() > 0).all()


def test_labels_by_construction() -> None:
    labels = load_labels()
    assert set(labels["row_id"]) == set(load_messy()["row_id"])
    counts = labels["difficulty_class"].value_counts().to_dict()
    assert counts == {c: ROWS_PER_CLASS for c in DIFFICULTY_CLASSES}
    assert (labels["label_origin"] == LABEL_ORIGIN).all()
    assert set(labels["split"]) == {TRAIN, DEVELOPMENT}
    uni_ids = set(load_universe()["entity_id"])
    matchable = labels[labels["difficulty_class"] != "no_public_match"]
    assert matchable["true_entity_id"].isin(uni_ids).all()
    assert matchable["true_buying_entity_id"].isin(uni_ids).all()
    no_match = labels[labels["difficulty_class"] == "no_public_match"]
    assert (no_match["true_entity_id"] == "").all()


def test_splits_never_straddle_a_buying_entity() -> None:
    labels = load_labels()
    b = labels[labels["true_buying_entity_id"] != ""]
    assert (b.groupby("true_buying_entity_id")["split"].nunique() == 1).all()


def test_pairs_point_at_rows_in_the_list() -> None:
    labels = load_labels()
    pairs = labels[labels["pair_row_id"] != ""]
    assert len(pairs) > 0
    assert pairs["pair_row_id"].isin(labels["row_id"]).all()


def test_no_blocked_names_anywhere_in_the_data() -> None:
    messy = pd.concat([load_messy(), load_evaluation_messy()])
    uni = load_universe()
    for name in list(messy["account_name"]) + list(uni["name"]):
        assert not is_blocked_name(name), name
    for variants in uni["name_variants"]:
        assert not any(is_blocked_name(v) for v in json.loads(variants))


def test_generator_reproduces_the_committed_files() -> None:
    uni = load_universe()
    no_match = pd.read_csv(SYNTH / NO_MATCH_FILE, dtype=str, keep_default_na=False)
    active = recent_annual_filers()
    messy, labels, priority = generate(uni, active, no_match, SEED)
    for df, name in ((messy, MESSY_FILE), (labels, LABELS_FILE), (priority, PRIORITY_FILE)):
        assert df.to_csv(index=False) == (SYNTH / name).read_text("utf-8"), name
    ev_messy, ev_labels = generate_evaluation(uni, active, no_match, messy, labels)
    for df, name in ((ev_messy, EVAL_MESSY_FILE), (ev_labels, EVAL_LABELS_FILE)):
        assert df.to_csv(index=False) == (SYNTH / name).read_text("utf-8"), name


def test_evaluation_list_shape_and_labels() -> None:
    messy, labels = load_evaluation_messy(), load_evaluation_labels()
    assert list(messy.columns) == MESSY_COLUMNS
    assert set(messy["row_id"]) == set(labels["row_id"])
    assert messy["row_id"].str.startswith("E").all() and messy["row_id"].is_unique
    assert (messy["is_synthetic"] == "True").all()
    assert set(labels["split"]) == {EVALUATION}
    assert (labels["label_origin"] == LABEL_ORIGIN).all()
    counts = labels["difficulty_class"].value_counts()
    assert set(counts.index) == set(DIFFICULTY_CLASSES)
    assert (counts <= EVALUATION_ROWS_PER_CLASS).all() and counts.sum() >= 100


def test_evaluation_list_shares_no_company_with_the_main_list() -> None:
    uni = load_universe()
    qid = dict(zip(uni["entity_id"], uni["qid"].fillna(""), strict=True))
    main, ev = load_labels(), load_evaluation_labels()

    def companies(lab: pd.DataFrame) -> set[str]:
        ids = set(lab["true_entity_id"]) | set(lab["true_buying_entity_id"])
        ids.discard("")
        return ids | {qid[i] for i in ids if qid.get(i)}

    assert not companies(main) & companies(ev)
    main_names = set(load_messy()["account_name"].str.casefold())
    assert not main_names & set(load_evaluation_messy()["account_name"].str.casefold())


def test_manifest_hashes_match_public_files() -> None:
    manifest = json.loads((PUBLIC / "MANIFEST.json").read_text("utf-8"))
    assert manifest["seed"] == SEED
    files = manifest["files"]
    assert files, "manifest lists no files"
    for name, meta in files.items():
        digest = hashlib.sha256((PUBLIC / name).read_bytes()).hexdigest()
        assert digest == meta["sha256"], name


def test_universe_ids_are_well_formed() -> None:
    uni = load_universe()
    assert uni["entity_id"].is_unique
    assert uni["entity_id"].str.match(r"^(cik:\d{10}|lei:[0-9A-Z]{20}|qid:Q\d+)$").all()
    self_parent = uni["ultimate_parent_entity_id"] == uni["entity_id"]
    assert not self_parent.any()


def test_committed_universe_is_what_unify_builds_from_the_public_tables() -> None:
    """data/public/universe.parquet is derived; a stale copy (unify changed, file not rebuilt)
    would score against the wrong candidates. Rebuild it in memory and compare."""
    import io

    buf = io.BytesIO()
    build_universe(load_public()).to_parquet(buf, index=False, compression="zstd")
    fresh = objectify(pd.read_parquet(io.BytesIO(buf.getvalue())))
    pd.testing.assert_frame_equal(fresh, load_universe())
