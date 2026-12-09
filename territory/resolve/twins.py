"""One company, one candidate: universe entities that share a Wikidata item.

The universe keeps one entity per SEC CIK. A Wikidata item can carry two or more CIKs (an
old and a new registrant, or a holding company and its operating company), so the same
company can appear as two entities with the same names and website. Left alone, the two
split one link probability between them, make a website key look ambiguous, and count as
two buying entities.

`canonical_map` picks one entity per Wikidata item: the one in the fetched SEC pool (it
carries filings), then one in the SEC ticker file, then one with an LEI, then the lowest
entity id. Matching, hard keys, the roll-up, and evaluation all use the canonical id.
"""

from __future__ import annotations

import json

import pandas as pd


def canonical_map(uni: pd.DataFrame) -> dict[str, str]:
    """entity_id to the canonical entity_id of its Wikidata item (itself when alone)."""
    out = {e: e for e in uni["entity_id"]}
    if not {"qid", "in_sec_pool", "sources", "lei"} <= set(uni.columns):
        return out  # a minimal universe (tests): every entity is its own company
    with_qid = uni[uni["qid"].map(lambda q: isinstance(q, str) and bool(q))]
    for _, grp in with_qid.groupby("qid", sort=True):
        if len(grp) < 2:
            continue
        ranked = sorted(
            grp.to_dict("records"),
            key=lambda r: (
                not bool(r["in_sec_pool"]),
                "sec_tickers" not in json.loads(r["sources"]),
                not (isinstance(r["lei"], str) and bool(r["lei"])),
                r["entity_id"],
            ),
        )
        head = ranked[0]["entity_id"]
        for r in ranked:
            out[r["entity_id"]] = head
    return out


def canon(entity_id: str | None, cmap: dict[str, str]) -> str | None:
    if not isinstance(entity_id, str) or not entity_id:
        return None
    return cmap.get(entity_id, entity_id)


def twin_groups(cmap: dict[str, str]) -> int:
    """How many canonical entities stand for two or more universe entities."""
    heads = pd.Series(list(cmap.values()))
    return int((heads.value_counts() > 1).sum())


def canonical_labels(labels: pd.DataFrame, cmap: dict[str, str]) -> pd.DataFrame:
    """Labels with true_entity_id and true_buying_entity_id mapped to canonical ids."""
    out = labels.copy()
    for col in ("true_entity_id", "true_buying_entity_id"):
        if col in out:
            out[col] = [cmap.get(e, e) if isinstance(e, str) and e else "" for e in out[col]]
    return out
