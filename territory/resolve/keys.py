"""Hard keys, tried before any fuzzy matching, in this order:

1. LEI: a valid ISO 17442 code in the row's LEI column that exists in the universe.
2. Website domain: the row's website (or a domain typed in the name field) equals the
   official website domain of exactly one entity.
3. Ticker: the name field is a ticker symbol held by exactly one entity.

A key that points at two or more entities is ambiguous and is left to the fuzzy matcher.
A hard key is a rule, not a certainty: its link probability is the key path's precision
measured on the training split (`key_path_probabilities`).
"""

from __future__ import annotations

import json
from collections import defaultdict

import pandas as pd

from territory.frames import nonempty

KEY_ORDER = ("hard:lei", "hard:domain", "hard:ticker")


def lei_is_valid(code: str | None) -> bool:
    """ISO 17442: 20 alphanumerics whose ISO 7064 MOD 97-10 remainder is 1."""
    if not isinstance(code, str) or len(code) != 20 or not code.isalnum():
        return False
    digits = "".join(str(int(c, 36)) for c in code.upper())
    return int(digits) % 97 == 1


def _index(uni: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    idx: dict[str, dict[str, set[str]]] = {
        "lei": defaultdict(set),
        "domain": defaultdict(set),
        "ticker": defaultdict(set),
    }
    for r in uni.to_dict("records"):
        if nonempty(r["lei"]):
            idx["lei"][r["lei"]].add(r["entity_id"])
        for d in json.loads(r["website_domains"]):
            idx["domain"][d].add(r["entity_id"])
        for t in json.loads(r["tickers"]):
            idx["ticker"][t.upper()].add(r["entity_id"])
    return idx


def hard_key_links(left: pd.DataFrame, uni: pd.DataFrame) -> pd.DataFrame:
    """One row per messy row that a hard key resolves: row_id, entity_id, key_path."""
    idx = _index(uni)
    out = []
    for r in left.to_dict("records"):
        checks = (
            ("hard:lei", "lei", r["lei"] if lei_is_valid(r["lei"]) else None),
            ("hard:domain", "domain", nonempty(r["domain"])),
            ("hard:ticker", "ticker", nonempty(r["ticker"])),
        )
        for path, table, key in checks:
            if not key:
                continue
            hits = idx[table].get(key, set())
            if len(hits) == 1:
                out.append({"row_id": r["row_id"], "entity_id": next(iter(hits)), "key_path": path})
                break
    return pd.DataFrame(out, columns=["row_id", "entity_id", "key_path"])


def key_path_probabilities(
    links: pd.DataFrame, labels: pd.DataFrame, prior: tuple[float, float] = (1.0, 1.0)
) -> dict[str, dict[str, float]]:
    """Posterior mean precision per key path on the training split, Beta(1, 1) prior.

    links: row_id, entity_id, key_path. labels: row_id, true_entity_id, split.
    """
    a, b = prior
    merged = links.merge(labels[["row_id", "true_entity_id", "split"]], on="row_id")
    train = merged[merged["split"] == "train"]
    out = {}
    for path in KEY_ORDER:
        sel = train[train["key_path"] == path]
        k = int((sel["entity_id"] == sel["true_entity_id"]).sum())
        n = int(len(sel))
        out[path] = {"correct": k, "n": n, "probability": (k + a) / (n + a + b)}
    return out
