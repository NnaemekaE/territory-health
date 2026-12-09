"""Hard keys, tried before any fuzzy matching, in this order:

1. LEI: a valid ISO 17442 code in the row's LEI column that exists in the universe.
2. Website domain: the row's website (or a domain typed in the name field) equals the
   official website domain of exactly one company.
3. Ticker: the name field is a ticker symbol held by exactly one company. A ticker of one or
   two characters (SHORT_TICKER_MAX) is also a plausible set of initials, so it counts only
   when another typed field agrees with the ticker's holder: its city, or one of its website
   domains. Otherwise the row goes to the fuzzy matcher, where initials, country, and city
   weigh every candidate.

Entities that share a Wikidata item count as one company (`territory.resolve.twins`), so a
website held by both is not ambiguous. A key that points at two or more companies is
ambiguous and is left to the fuzzy matcher.

A hard key is a rule, not a certainty: its link probability is the key path's precision on
the training split with a Beta(1, 1) prior (`key_path_probabilities`).
"""

from __future__ import annotations

import json
from collections import defaultdict

import pandas as pd

from territory.frames import nonempty
from territory.resolve.twins import canonical_map
from territory.text import normalize_city

KEY_ORDER = ("hard:lei", "hard:domain", "hard:ticker")
# Tuned on the development split (ADR 001, "History"): tickers of one or two characters need
# a second typed field that agrees.
SHORT_TICKER_MAX = 2


def lei_is_valid(code: str | None) -> bool:
    """ISO 17442: 20 alphanumerics whose ISO 7064 MOD 97-10 remainder is 1."""
    if not isinstance(code, str) or len(code) != 20 or not code.isalnum():
        return False
    digits = "".join(str(int(c, 36)) for c in code.upper())
    return int(digits) % 97 == 1


def _index(uni: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    cmap = canonical_map(uni)
    idx: dict[str, dict[str, set[str]]] = {
        "lei": defaultdict(set),
        "domain": defaultdict(set),
        "ticker": defaultdict(set),
    }
    for r in uni.to_dict("records"):
        e = cmap[r["entity_id"]]
        if nonempty(r["lei"]):
            idx["lei"][r["lei"]].add(e)
        for d in json.loads(r["website_domains"]):
            idx["domain"][d].add(e)
        for t in json.loads(r["tickers"]):
            idx["ticker"][t.upper()].add(e)
    return idx


def _corroborates(row: dict, entity_ids: list[str], uni_by_id: dict[str, dict]) -> bool:
    """A typed city or website that agrees with any record of the company."""
    city, domain = nonempty(row.get("city")), nonempty(row.get("domain"))
    for eid in entity_ids:
        e = uni_by_id.get(eid, {})
        if city and normalize_city(e.get("city")) == city:
            return True
        if domain and domain in json.loads(e.get("website_domains") or "[]"):
            return True
    return False


def hard_key_links(left: pd.DataFrame, uni: pd.DataFrame) -> pd.DataFrame:
    """One row per messy row that a hard key resolves: row_id, entity_id, key_path.

    left: row_id, lei, domain, ticker, and (optional) normalized city."""
    idx = _index(uni)
    cmap = canonical_map(uni)
    members: dict[str, list[str]] = defaultdict(list)
    for e, c in cmap.items():
        members[c].append(e)
    uni_by_id = {r["entity_id"]: r for r in uni.to_dict("records")} if "city" in uni else {}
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
            if len(hits) != 1:
                continue
            eid = next(iter(hits))
            if (
                path == "hard:ticker"
                and len(key) <= SHORT_TICKER_MAX
                and not _corroborates(r, members[eid], uni_by_id)
            ):
                continue
            out.append({"row_id": r["row_id"], "entity_id": eid, "key_path": path})
            break
    return pd.DataFrame(out, columns=["row_id", "entity_id", "key_path"])


def key_path_probabilities(
    links: pd.DataFrame, labels: pd.DataFrame, prior: tuple[float, float] = (1.0, 1.0)
) -> dict[str, dict[str, float]]:
    """Posterior mean precision per key path on the training split, Beta(1, 1) prior.

    links: row_id, entity_id, key_path. labels: row_id, true_entity_id (canonical), split.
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
