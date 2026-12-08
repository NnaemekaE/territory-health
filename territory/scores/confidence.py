"""Confidence: the weakest link on the evidence path from the typed row to the facts shown.

confidence = min(link probability, tier of the identity source, tier of the GLEIF
relationship when the row is rolled up to a parent). Source tiers are ASSUMPTIONS set in
territory/config.py. Coverage, freshness, and confidence are kept as three separate numbers
and are never blended into one score.
"""

from __future__ import annotations

import json
import math

from territory.config import SOURCE_TIER


def identity_tier(entity: dict) -> tuple[float, str]:
    sources = json.loads(entity["sources"])
    if entity.get("in_sec_pool") or "sec_tickers" in sources:
        return SOURCE_TIER["sec"], "sec"
    if entity.get("lei"):
        key = (
            "gleif_fully_corroborated"
            if entity.get("gleif_corroboration") == "FULLY_CORROBORATED"
            else "gleif_other"
        )
        return SOURCE_TIER[key], key
    return SOURCE_TIER["wikidata"], "wikidata"


def confidence(
    link_probability: float | None, entity: dict | None, via_parent: bool
) -> tuple[float, str]:
    """(confidence, the step that set it)."""
    if link_probability is None or entity is None or math.isnan(link_probability):
        return 0.0, "no link"
    steps = [(float(link_probability), "link probability")]
    tier, name = identity_tier(entity)
    steps.append((tier, f"identity source ({name})"))
    if via_parent:
        steps.append((SOURCE_TIER["gleif_other"], "GLEIF parent relationship"))
    value, why = min(steps, key=lambda s: s[0])
    return value, why
