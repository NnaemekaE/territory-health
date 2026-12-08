"""Confidence is the weakest step on the evidence path, never a blend."""

from __future__ import annotations

import json
import math

from territory.config import SOURCE_TIER
from territory.scores.confidence import confidence, identity_tier


def _ent(**kw) -> dict:
    base = {
        "sources": json.dumps(["wikidata"]),
        "in_sec_pool": False,
        "lei": "",
        "gleif_corroboration": "",
    }
    base.update(kw)
    return base


def test_identity_tiers() -> None:
    assert identity_tier(_ent(in_sec_pool=True))[1] == "sec"
    assert identity_tier(_ent(lei="X", gleif_corroboration="FULLY_CORROBORATED"))[1] == (
        "gleif_fully_corroborated"
    )
    assert identity_tier(_ent(lei="X"))[1] == "gleif_other"
    assert identity_tier(_ent())[1] == "wikidata"


def test_confidence_takes_the_minimum() -> None:
    assert confidence(0.999, _ent(in_sec_pool=True), False) == (
        SOURCE_TIER["sec"],
        "identity source (sec)",
    )
    assert confidence(0.7, _ent(in_sec_pool=True), False) == (0.7, "link probability")
    value, why = confidence(0.999, _ent(in_sec_pool=True), True)
    assert value == SOURCE_TIER["gleif_other"] and why == "GLEIF parent relationship"


def test_no_link_is_zero() -> None:
    assert confidence(None, _ent(), False) == (0.0, "no link")
    assert confidence(math.nan, _ent(), False) == (0.0, "no link")
    assert confidence(0.9, None, False) == (0.0, "no link")
