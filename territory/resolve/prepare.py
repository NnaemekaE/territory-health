"""Matching features for the messy rows (left) and the candidate universe (right).

The universe is exploded to one record per name variant (registered name, SEC ticker-file
title, Wikidata label, GLEIF legal and other names, former SEC names), so a row can match any
name an entity is known by. Scores are later collapsed to one per (row, entity). Records of
entities on the same Wikidata item carry the canonical entity id (`territory.resolve.twins`),
so one company is one candidate.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from territory.frames import objectify
from territory.resolve.twins import canonical_map
from territory.text import (
    country_iso2,
    initials,
    normalize_city,
    normalize_name,
    skeleton,
    website_domain,
)

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9]{0,4}([.\-][A-Z])?$")


def looks_like_domain(name: str) -> str | None:
    text = name.strip()
    if " " in text or "." not in text:
        return None
    return website_domain(text)


def _common(name: str) -> dict[str, object]:
    norm = normalize_name(name)
    toks = norm.split()
    inits = initials(name)
    return {
        "name_norm": norm or None,
        "name_tokens": sorted(set(toks)) or None,
        "first_token": toks[0] if toks else None,
        "second_token": toks[1] if len(toks) > 1 else None,
        "skeleton": skeleton(toks[0]) if toks else None,
        # One letter says nothing about a match, so it is missing, not a disagreement.
        "initials": inits if len(inits) >= 2 else None,
    }


def messy_features(messy: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in messy.to_dict("records"):
        raw = str(r["account_name"])
        name_domain = looks_like_domain(raw)
        # "acme.com" typed in the name field: match on the domain and on its first label.
        name_for_match = name_domain.split(".")[0] if name_domain else raw
        feats = _common(name_for_match)
        site = website_domain(r.get("website")) or name_domain
        ticker = raw.strip() if TICKER_RE.match(raw.strip()) else None
        rows.append(
            {
                "unique_id": r["row_id"],
                "row_id": r["row_id"],
                "account_name": raw,
                **feats,
                "country": country_iso2(r.get("country")),
                "city": normalize_city(r.get("city")),
                "domain": site,
                "lei": (str(r.get("lei") or "").strip().upper() or None),
                "ticker": ticker,
            }
        )
    return objectify(pd.DataFrame(rows))


def universe_records(uni: pd.DataFrame) -> pd.DataFrame:
    cmap = canonical_map(uni)
    rows = []
    for r in uni.to_dict("records"):
        domains = json.loads(r["website_domains"])
        for k, name in enumerate(json.loads(r["name_variants"])):
            feats = _common(name)
            if not feats["name_norm"]:
                continue
            rows.append(
                {
                    "unique_id": f"{r['entity_id']}#{k}",
                    "entity_id": cmap[r["entity_id"]],
                    "variant": name,
                    **feats,
                    "country": r["country"],
                    "city": normalize_city(r["city"]),
                    "domain": domains[0] if domains else None,
                }
            )
    out = pd.DataFrame(rows)
    # A variant identical (after normalization) to an earlier one adds nothing.
    out = out.drop_duplicates(["entity_id", "name_norm"], keep="first")
    return objectify(out.reset_index(drop=True))
