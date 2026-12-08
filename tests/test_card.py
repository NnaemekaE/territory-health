"""The new-opportunity card: empty versus resolved, facts only behind High or Medium."""

from __future__ import annotations

import pandas as pd

from territory.card import card_from_account, resolve_one
from territory.config import DERIVED
from territory.pipeline import SLOTS_FILE, load_accounts
from territory.universe.unify import load_universe


def _inputs():
    acc = load_accounts()
    slots = pd.read_csv(DERIVED / SLOTS_FILE, dtype=str, keep_default_na=False)
    slots["fresh"] = slots["fresh"].map({"True": True, "False": False}).astype(object)
    ents = {r["entity_id"]: r for r in load_universe().to_dict("records")}
    return acc, slots, ents


def test_facts_only_for_high_and_medium() -> None:
    acc, slots, ents = _inputs()
    for a in acc.to_dict("records"):
        card = card_from_account(a, slots, ents)
        assert card["empty"]["title"] == a["account_name"]
        assert "starts empty" in card["empty"]["note"]
        facts = card["resolved"].get("facts") or []
        if a["badge"] in ("High", "Medium"):
            assert card["resolved"]["state"] == "resolved"
        else:
            assert facts == [], a["row_id"]


def test_resolve_one_is_deterministic() -> None:
    acc, _, _ = _inputs()
    name = acc.sort_values("row_id").iloc[0]["account_name"]
    a = resolve_one(name, country="US")
    b = resolve_one(name, country="US")
    assert a == b
    assert a["resolved"]["badge"] in ("High", "Medium", "Verify before quoting", "No public match")
