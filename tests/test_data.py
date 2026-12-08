"""The committed data: the SYNTHETIC list, its labels, the universe, and the manifest."""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from territory.config import DIFFICULTY_CLASSES, PUBLIC, ROWS_PER_CLASS, SEED, SYNTH
from territory.messy.generate import (
    LABEL_ORIGIN,
    LABELS_FILE,
    MESSY_COLUMNS,
    MESSY_FILE,
    PRIORITY_FILE,
    generate,
    load_labels,
    load_messy,
    recent_annual_filers,
)
from territory.text import is_blocked_name
from territory.universe.build import NO_MATCH_FILE
from territory.universe.unify import load_universe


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
    assert set(labels["split"]) == {"train", "heldout"}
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
    messy = load_messy()
    uni = load_universe()
    for name in list(messy["account_name"]) + list(uni["name"]):
        assert not is_blocked_name(name), name
    for variants in uni["name_variants"]:
        assert not any(is_blocked_name(v) for v in json.loads(variants))


def test_generator_reproduces_the_committed_files() -> None:
    uni = load_universe()
    no_match = pd.read_csv(SYNTH / NO_MATCH_FILE, dtype=str, keep_default_na=False)
    messy, labels, priority = generate(uni, recent_annual_filers(), no_match, SEED)
    for df, name in ((messy, MESSY_FILE), (labels, LABELS_FILE), (priority, PRIORITY_FILE)):
        assert df.to_csv(index=False) == (SYNTH / name).read_text("utf-8"), name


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
