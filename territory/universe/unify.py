"""Merge Wikidata, SEC, and GLEIF tables into one candidate universe (offline).

One row per real-world entity:
- `cik:##########` for anything with an SEC CIK (from the submissions JSON, or from Wikidata
  P5531 when the company is outside the SEC pool),
- `lei:XXXXXXXXXXXXXXXXXXXX` for a GLEIF entity that no CIK item points to.

The columns start with asofkit's entities columns (entity_id, cik, lei, qid, name,
former_names, sic, country) and add what resolution, roll-up, and scoring need. Identity
fields are current values at retrieval time and are not as-of safe.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from territory.config import PUBLIC
from territory.frames import nonempty, objectify
from territory.text import clean, website_domain
from territory.universe.build import FILES, TICKERS_FILE
from territory.universe.wikidata import COUNTRY_QIDS

UNIVERSE_FILE = "universe.parquet"


def load_public(public: Path = PUBLIC) -> dict[str, pd.DataFrame]:
    tables = {k: objectify(pd.read_parquet(public / v)) for k, v in FILES.items()}
    tick = public / TICKERS_FILE
    tables["sec_tickers"] = (
        objectify(pd.read_parquet(tick))
        if tick.exists()
        else pd.DataFrame(columns=["cik", "ticker", "title", "retrieved_at"])
    )
    return tables


def valid_cik(cik: Any) -> str | None:
    """A CIK has 1 to 10 digits. Some Wikidata P5531 values are longer; they are ignored."""
    c = nonempty(cik)
    return c if c and c.isdigit() and len(c) == 10 else None


def _j(s: Any) -> list:
    if isinstance(s, list):
        return s
    if s is None or (isinstance(s, float) and pd.isna(s)) or s == "":
        return []
    return json.loads(s)


def _dedupe(names: list[str]) -> list[str]:
    seen, out = set(), []
    for n in names:
        n = clean(n)
        key = n.lower()
        if n and key not in seen:
            seen.add(key)
            out.append(n)
    return out


def build_universe(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    wd = t["wikidata"].copy()
    for col in ("leis", "websites", "exchanges", "countries", "parents"):
        wd[col] = wd[col].map(_j)
    wd["cik"] = pd.Series([valid_cik(c) for c in wd["cik"]], index=wd.index, dtype=object)
    sec = t["sec_companies"].set_index("cik")
    gl = t["gleif_entities"].copy()
    gl["other_names"] = gl["other_names"].map(_j)
    gl = gl.set_index("lei")
    rels = t["gleif_relationships"]
    ult = rels[
        (rels["relationship_type"] == "IS_ULTIMATELY_CONSOLIDATED_BY")
        & (rels["relationship_status"] == "ACTIVE")
    ]
    ult_parent = dict(zip(ult["child_lei"], ult["parent_lei"], strict=True))
    rel_by_child = {r["child_lei"]: r for r in ult.to_dict("records")}

    # CIK-keyed entities: Wikidata CIK items plus the SEC pool.
    by_cik: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"qids": [], "labels": [], "leis": [], "websites": [], "countries": []}
    )
    for r in wd.sort_values(["cik", "qid"], na_position="last").to_dict("records"):
        if not r["cik"]:
            continue
        e = by_cik[r["cik"]]
        e["qids"].append(r["qid"])
        e["labels"].append(r["label"])
        e["leis"].extend(r["leis"])
        e["websites"].extend(r["websites"])
        e["countries"].extend(r["countries"])
    for cik in sec.index:
        _ = by_cik[cik]
    # The SEC ticker file (when it loaded): every listed registrant, with its tickers.
    tick = t.get("sec_tickers", pd.DataFrame(columns=["cik", "ticker", "title"]))
    tickers_of: dict[str, list[str]] = defaultdict(list)
    title_of: dict[str, str] = {}
    ticker_at: dict[str, Any] = {}
    for r in tick.to_dict("records"):
        tickers_of[r["cik"]].append(r["ticker"])
        title_of.setdefault(r["cik"], r["title"])
        ticker_at.setdefault(r["cik"], r.get("retrieved_at", pd.NaT))
        _ = by_cik[r["cik"]]

    # LEI -> CIK, one owner per LEI (the lowest CIK when Wikidata gives several).
    lei_owner: dict[str, str] = {}
    for cik in sorted(by_cik):
        for lei in sorted(set(by_cik[cik]["leis"])):
            if lei in gl.index:
                lei_owner.setdefault(lei, cik)

    # QID and website for LEIs that are not on a CIK item.
    lei_wd: dict[str, dict[str, Any]] = {}
    for r in wd[wd["cik"].isna()].sort_values("qid").to_dict("records"):
        for lei in r["leis"]:
            lei_wd.setdefault(lei, r)

    rows: list[dict[str, Any]] = []
    for cik in sorted(by_cik):
        e = by_cik[cik]
        leis = [lei for lei in sorted(set(e["leis"])) if lei_owner.get(lei) == cik]
        lei = leis[0] if leis else None
        g = gl.loc[lei] if lei else None
        s = sec.loc[cik] if cik in sec.index else None
        names = []
        if s is not None:
            names.append(s["name"])
        if cik in title_of:
            names.append(title_of[cik])
        names += e["labels"]
        if g is not None:
            names.append(g["legal_name"])
            names += list(g["other_names"])
        former = _j(s["former_names"]) if s is not None else []
        domains = [website_domain(w) for w in e["websites"]]
        if s is not None and s["website"]:
            domains.insert(0, website_domain(s["website"]))
        domains = sorted({d for d in domains if d})
        country = None
        city = None
        if s is not None:
            country = s["country"] or None
            city = s["city"] or None
        if g is not None:
            country = country or (g["hq_country"] or g["legal_country"] or None)
            city = city or (g["hq_city"] or g["legal_city"] or None)
        if country is None:
            iso = [COUNTRY_QIDS[q] for q in e["countries"] if q in COUNTRY_QIDS]
            country = iso[0] if iso else None
        sources = ["wikidata"] if e["qids"] else []
        if s is not None:
            sources.append("sec")
        if cik in title_of:
            sources.append("sec_tickers")
        tickers = _j(s["tickers"]) if s is not None else []
        tickers += [x for x in tickers_of.get(cik, []) if x not in tickers]
        if g is not None:
            sources.append("gleif")
        rows.append(
            _row(
                entity_id=f"cik:{cik}",
                cik=cik,
                lei=lei,
                qid=e["qids"][0] if e["qids"] else None,
                names=_dedupe(names + former),
                former=former,
                sic=(s["sic"] if s is not None else "") or None,
                country=country,
                city=city,
                domains=domains,
                tickers=tickers,
                sources=sources,
                sec=s,
                g=g,
                ult_parent=ult_parent.get(lei) if lei else None,
                rel=rel_by_child.get(lei) if lei else None,
                ticker_retrieved_at=ticker_at.get(cik, pd.NaT),
            )
        )

    for lei in sorted(gl.index):
        if lei in lei_owner:
            continue
        g = gl.loc[lei]
        w = lei_wd.get(lei)
        names = [g["legal_name"], *list(g["other_names"])]
        domains: list[str] = []
        if w is not None:
            names.append(w["label"])
            domains = sorted({d for d in (website_domain(x) for x in w["websites"]) if d})
        rows.append(
            _row(
                entity_id=f"lei:{lei}",
                cik=None,
                lei=lei,
                qid=w["qid"] if w is not None else None,
                names=_dedupe(names),
                former=[],
                sic=None,
                country=g["hq_country"] or g["legal_country"] or None,
                city=g["hq_city"] or g["legal_city"] or None,
                domains=domains,
                tickers=[],
                sources=["gleif"] + (["wikidata"] if w is not None else []),
                sec=None,
                g=g,
                ult_parent=ult_parent.get(lei),
                rel=rel_by_child.get(lei),
            )
        )

    uni = objectify(pd.DataFrame(rows))
    lei_to_entity = {
        lei: eid for lei, eid in zip(uni["lei"], uni["entity_id"], strict=True) if nonempty(lei)
    }
    parent_ids = [lei_to_entity.get(x) if nonempty(x) else None for x in uni["ultimate_parent_lei"]]
    # A self-referencing relationship means the entity is the top of its group.
    self_ref = [p == e for p, e in zip(parent_ids, uni["entity_id"], strict=True)]
    uni["ultimate_parent_entity_id"] = pd.Series(
        [None if s else p for p, s in zip(parent_ids, self_ref, strict=True)],
        index=uni.index,
        dtype=object,
    )
    uni["ultimate_parent_lei"] = pd.Series(
        [None if s else p for p, s in zip(uni["ultimate_parent_lei"], self_ref, strict=True)],
        index=uni.index,
        dtype=object,
    )
    return objectify(uni.sort_values("entity_id").reset_index(drop=True))


def _row(
    *,
    entity_id: str,
    cik: str | None,
    lei: str | None,
    qid: str | None,
    names: list[str],
    former: list[str],
    sic: str | None,
    country: str | None,
    city: str | None,
    domains: list[str],
    tickers: list[str],
    sources: list[str],
    sec: pd.Series | None,
    g: pd.Series | None,
    ult_parent: str | None,
    rel: dict[str, Any] | None,
    ticker_retrieved_at: Any = pd.NaT,
) -> dict[str, Any]:
    if g is None:
        link_kind = "no_lei"
    elif ult_parent:
        link_kind = "relationship"
    elif g["ultimate_parent_link"] == "relationship":
        link_kind = "relationship_not_fetched"
    else:
        link_kind = g["ultimate_parent_link"]  # exception or none
    return {
        "entity_id": entity_id,
        "cik": cik,
        "lei": lei,
        "qid": qid,
        "name": names[0] if names else "",
        "former_names": json.dumps(former),
        "sic": sic,
        "country": country,
        "city": city,
        "name_variants": json.dumps(names),
        "website_domains": json.dumps(domains),
        "tickers": json.dumps(tickers),
        "sources": json.dumps(sorted(set(sources))),
        "in_sec_pool": sec is not None,
        "filer_status": sec["filer_status"] if sec is not None else None,
        "fiscal_year_end": sec["fiscal_year_end"] if sec is not None else None,
        "entity_type": sec["entity_type"] if sec is not None else None,
        # The submissions snapshot for pool companies; the ticker file for the rest.
        "sec_retrieved_at": sec["retrieved_at"] if sec is not None else ticker_retrieved_at,
        "gleif_role": g["slice_role"] if g is not None else None,
        "gleif_category": g["category"] if g is not None else None,
        "gleif_registration_status": g["registration_status"] if g is not None else None,
        "gleif_next_renewal": g["next_renewal_date"] if g is not None else pd.NaT,
        "gleif_corroboration": g["corroboration_level"] if g is not None else None,
        "gleif_legal_country": g["legal_country"] if g is not None else None,
        "parent_link_kind": link_kind,
        "ultimate_parent_lei": ult_parent,
        "hierarchy_known_at": rel["known_at"] if rel else pd.NaT,
        "hierarchy_registration_status": rel["registration_status"] if rel else None,
    }


def write_universe(public: Path = PUBLIC) -> pd.DataFrame:
    uni = build_universe(load_public(public))
    uni.to_parquet(public / UNIVERSE_FILE, index=False, compression="zstd")
    return uni


def load_universe(public: Path = PUBLIC) -> pd.DataFrame:
    return objectify(pd.read_parquet(public / UNIVERSE_FILE))


if __name__ == "__main__":
    u = write_universe()
    print(f"universe: {len(u)} entities")
