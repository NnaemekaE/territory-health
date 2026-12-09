"""`make data`: fetch the public candidate universe and write derived tables to data/public.

Network steps, all cached under cache/ (gitignored) so a rebuild reuses responses:

1. Wikidata: confirm property ids; every item with a CIK (P5531); listed GB, DE, FR
   companies with an LEI; QIDs for every LEI in the GLEIF slice.
2. SEC: one request for the ticker file (it may be refused with the default User-Agent; the
   manifest records the outcome); then the
   submissions JSON (plus paged history when needed) and companyfacts for a seeded sample of
   CIKs that Wikidata lists on NYSE or NASDAQ.
3. GLEIF: LEI records for every Wikidata LEI; subsidiaries (ultimate children) of seeded US
   and non-US anchor groups in four countries; seeded random pages of active general
   entities per country; the ultimate-parent relationship of every sampled entity that has
   one.
4. Fabricated names for the no-match class are checked against GLEIF full-text search.

Excluded companies, their subsidiaries, and any record carrying a blocked phrase are dropped
before anything is written. Only derived identity fields, dates, ids, and links are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from asofkit import SecHttpError, cik10, entity_id_for_cik
from asofkit.schemas import COLUMNS
from asofkit.submissions import FILINGS_COLUMNS
from territory.config import (
    GLEIF_CHILD_PAGES,
    GLEIF_COUNTRIES,
    GLEIF_NONUS_ANCHORS_PER_COUNTRY,
    GLEIF_SAMPLE_PAGES_PER_COUNTRY,
    GLEIF_US_ANCHORS,
    PUBLIC,
    SEC_POOL_SIZE,
    SEED,
    SYNTH,
)
from territory.messy.fabricate import candidate_fabricated_names
from territory.text import clean, is_blocked_name
from territory.universe import gleif, sec, wikidata

FILES = {
    "wikidata": "wikidata_items.parquet",
    "sec_companies": "sec_companies.parquet",
    "sec_filings": "sec_filings.parquet",
    "sec_events": "sec_events.parquet",
    "sec_facts": "sec_facts.parquet",
    "gleif_entities": "gleif_entities.parquet",
    "gleif_relationships": "gleif_relationships.parquet",
}
# Written only when www.sec.gov serves the ticker file; an existing copy is kept otherwise.
TICKERS_FILE = "sec_tickers.parquet"
NO_MATCH_FILE = "no_match_names_SYNTHETIC.csv"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _strings(row: dict[str, Any]) -> Iterable[str]:
    for v in row.values():
        if isinstance(v, str):
            yield v
        elif isinstance(v, list | tuple):
            yield from (x for x in v if isinstance(x, str))


def row_blocked(row: dict[str, Any]) -> bool:
    return any(is_blocked_name(s) for s in _strings(row))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype).startswith("str"):
            df[col] = df[col].map(lambda v: clean(v) if isinstance(v, str) else v)
    df.to_parquet(path, index=False, compression="zstd")


# ---------------------------------------------------------------- Wikidata


def fetch_wikidata(client) -> dict[str, Any]:
    props = wikidata.verify_properties(client)
    for pid, label in wikidata.EXPECTED_LABELS.items():
        if props[pid]["label"] != label:
            raise SystemExit(f"Wikidata {pid} is {props[pid]['label']!r}, expected {label!r}")
    cik_df, cik_at = wikidata.cik_items(client)
    nonus_qids = [q for q, c in wikidata.COUNTRY_QIDS.items() if c != "US"]
    listed_df, listed_at = wikidata.listed_items_with_lei(client, nonus_qids)
    log(f"wikidata: {len(cik_df)} CIK rows, {len(listed_df)} listed non-US rows with LEI")
    return {
        "properties": props,
        "cik_items": cik_df,
        "cik_items_at": cik_at,
        "listed_nonus": listed_df,
        "listed_nonus_at": listed_at,
    }


# ---------------------------------------------------------------- SEC


def choose_sec_pool(cik_df: pd.DataFrame, rng: np.random.Generator) -> list[str]:
    listed = cik_df[
        cik_df["exchanges"].map(lambda xs: wikidata.NYSE in xs or wikidata.NASDAQ in xs)
    ]
    listed = listed[~listed.apply(lambda r: row_blocked(r.to_dict()), axis=1)]
    ciks = sorted(set(listed["cik"]))
    n = min(SEC_POOL_SIZE, len(ciks))
    return sorted(rng.choice(ciks, size=n, replace=False).tolist())


def fetch_sec(client, pool: list[str]) -> dict[str, Any]:
    outcome, tickers = sec.try_ticker_file(client)
    log(f"sec: ticker file: {outcome}")
    companies: list[sec.SecCompany] = []
    missing: list[str] = []
    for i, cik in enumerate(pool, 1):
        try:
            companies.append(sec.fetch_sec_company(client, cik))
        except SecHttpError as exc:
            if exc.status != 404:
                raise
            missing.append(cik)
        if i % 25 == 0:
            log(f"sec: {i}/{len(pool)} companies ({client.network_requests} requests)")
    return {
        "ticker_file_outcome": outcome,
        "ticker_file": tickers,
        "companies": companies,
        "missing": missing,
    }


# ---------------------------------------------------------------- GLEIF


def _records_to_frame(records: Iterable[dict], role: str) -> pd.DataFrame:
    rows = []
    for rec in records:
        r = gleif.record_row(rec)
        r["slice_role"] = role
        rows.append(r)
    return pd.DataFrame(rows)


def fetch_gleif(
    client,
    wd: dict[str, Any],
    sec_companies: list[sec.SecCompany],
    rng: np.random.Generator,
) -> dict[str, Any]:
    frames: list[pd.DataFrame] = []
    rels: list[dict] = []

    # 1. LEI records for every LEI Wikidata attaches to a CIK item.
    cik_leis = sorted({x for xs in wd["cik_items"]["leis"] for x in xs if len(x) == 20})
    recs = gleif.records_by_lei(client, cik_leis)
    wd_frame = _records_to_frame(recs, "wikidata_cik_lei")
    frames.append(wd_frame)
    log(f"gleif: {len(wd_frame)} records for {len(cik_leis)} Wikidata CIK-item LEIs")

    # 2. US anchors: SEC pool companies whose Wikidata LEI resolves in GLEIF.
    pool_ciks = {c.identity["cik"] for c in sec_companies}
    lei_of_cik: dict[str, str] = {}
    found = set(wd_frame["lei"]) if len(wd_frame) else set()
    for r in wd["cik_items"].itertuples(index=False):
        if r.cik in pool_ciks:
            for lei in r.leis:
                if lei in found:
                    lei_of_cik.setdefault(r.cik, lei)
    us_candidates = sorted(set(lei_of_cik.values()))
    n_us = min(GLEIF_US_ANCHORS, len(us_candidates))
    us_anchors = sorted(rng.choice(us_candidates, size=n_us, replace=False).tolist())

    # 3. Non-US anchors: listed GB, DE, FR groups with an LEI.
    listed = wd["listed_nonus"]
    listed = listed[~listed.apply(lambda r: row_blocked(r.to_dict()), axis=1)]
    nonus_leis: list[str] = []
    for qid, code in wikidata.COUNTRY_QIDS.items():
        if code == "US":
            continue
        pool = sorted({lei for row in listed[listed["country_qid"] == qid]["leis"] for lei in row})
        k = min(GLEIF_NONUS_ANCHORS_PER_COUNTRY, len(pool))
        nonus_leis += sorted(rng.choice(pool, size=k, replace=False).tolist())
    nonus_recs = gleif.records_by_lei(client, nonus_leis)
    frames.append(_records_to_frame(nonus_recs, "anchor_nonus"))
    nonus_anchors = sorted(gleif.record_row(r)["lei"] for r in nonus_recs)
    log(f"gleif: {len(us_anchors)} US anchors, {len(nonus_anchors)} non-US anchors")

    # 4. Subsidiaries of every anchor, with their relationship records.
    for i, lei in enumerate(us_anchors + nonus_anchors, 1):
        kids = gleif.ultimate_children(client, lei, GLEIF_CHILD_PAGES)
        kid_rels = gleif.ultimate_child_relationships(client, lei, GLEIF_CHILD_PAGES)
        frames.append(_records_to_frame(kids, "subsidiary"))
        rels.extend(gleif.relationship_row(r) for r in kid_rels)
        if i % 10 == 0:
            log(f"gleif: children of {i} anchors ({client.network_requests} requests)")

    # 5. Seeded random pages of active general entities per country. GLEIF serves at most the
    # first 10,000 results of a query by page number, so the draw is over those pages only.
    for country in GLEIF_COUNTRIES:
        _, last = gleif.country_page(client, country, 1)
        top = max(2, min(last, gleif.MAX_PAGE_NUMBER))
        pages = sorted(
            int(x)
            for x in rng.choice(
                np.arange(2, top + 1), size=GLEIF_SAMPLE_PAGES_PER_COUNTRY, replace=False
            )
        )
        for p in pages:
            recs, _ = gleif.country_page(client, country, int(p))
            frames.append(_records_to_frame(recs, f"sample_{country}"))
        log(f"gleif: sample pages {pages} of {last} for {country}")

    ents = pd.concat(frames, ignore_index=True)
    ents = ents.drop_duplicates("lei", keep="first").reset_index(drop=True)

    # 6. Ultimate parents of sampled and Wikidata entities that report one.
    known_children = {r["child_lei"] for r in rels}
    need = ents[
        (ents["ultimate_parent_link"] == "relationship") & ~ents["lei"].isin(known_children)
    ]["lei"].tolist()
    log(f"gleif: fetching {len(need)} ultimate-parent relationships")
    for i, lei in enumerate(sorted(need), 1):
        rec = gleif.ultimate_parent_relationship(client, lei)
        if rec is not None:
            rels.append(gleif.relationship_row(rec))
        if i % 50 == 0:
            log(f"gleif: {i}/{len(need)} parents ({client.network_requests} requests)")

    rel_df = pd.DataFrame(rels).drop_duplicates(["child_lei", "parent_lei", "relationship_type"])
    parents = sorted(set(rel_df["parent_lei"]) - set(ents["lei"])) if len(rel_df) else []
    if parents:
        frames2 = _records_to_frame(gleif.records_by_lei(client, parents), "parent")
        ents = pd.concat([ents, frames2], ignore_index=True).drop_duplicates("lei")
    return {
        "entities": ents.reset_index(drop=True),
        "relationships": rel_df.reset_index(drop=True),
        "us_anchors": us_anchors,
        "nonus_anchors": nonus_anchors,
    }


# ---------------------------------------------------------------- exclusion


def blocked_ids(
    wd_items: pd.DataFrame, sec_ids: pd.DataFrame, g_ents: pd.DataFrame, g_rels: pd.DataFrame
) -> tuple[set[str], set[str], set[str]]:
    """CIKs, LEIs, and QIDs to drop: blocked names, then everything under a blocked parent."""
    bad_cik = {r["cik"] for r in sec_ids.to_dict("records") if row_blocked(r)}
    bad_lei = {r["lei"] for r in g_ents.to_dict("records") if row_blocked(r)}
    bad_qid = set()
    for r in wd_items.to_dict("records"):
        if row_blocked(r):
            bad_qid.add(r["qid"])
            bad_cik.update([r["cik"]] if r.get("cik") else [])
            bad_lei.update(r.get("leis") or [])
    changed = True
    while changed:
        changed = False
        for r in wd_items.to_dict("records"):
            hit = (
                r["qid"] in bad_qid
                or set(r.get("parents") or []) & bad_qid
                or (r.get("cik") and r["cik"] in bad_cik)
                or set(r.get("leis") or []) & bad_lei
            )
            if hit:
                new = {r["qid"]} - bad_qid
                new_c = ({r["cik"]} if r.get("cik") else set()) - bad_cik
                new_l = set(r.get("leis") or []) - bad_lei
                if new or new_c or new_l:
                    bad_qid |= new
                    bad_cik |= new_c
                    bad_lei |= new_l
                    changed = True
        for r in g_rels.to_dict("records"):
            if r["parent_lei"] in bad_lei and r["child_lei"] not in bad_lei:
                bad_lei.add(r["child_lei"])
                changed = True
    return bad_cik, bad_lei, bad_qid


# ---------------------------------------------------------------- no-match names


def vet_fabricated_names(client, universe_names: set[str], n_keep: int = 40) -> pd.DataFrame:
    rows = []
    for cand in candidate_fabricated_names(SEED, 80):
        if len(rows) >= n_keep:
            break
        if cand["coined_token"].lower() in universe_names or is_blocked_name(cand["name"]):
            continue
        hits = gleif.fulltext_total(client, cand["coined_token"])
        if hits == 0:
            rows.append(dict(cand, gleif_fulltext_hits_for_coined_token=0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main


def build(refresh: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    wd_client = wikidata.make_client(refresh=refresh)
    sec_client = sec.make_client(refresh=refresh)
    g_client = gleif.make_client(refresh=refresh)

    wd = fetch_wikidata(wd_client)
    pool = choose_sec_pool(wd["cik_items"], rng)
    log(f"sec: pool of {len(pool)} CIKs")
    s = fetch_sec(sec_client, pool)
    g = fetch_gleif(g_client, wd, s["companies"], rng)

    # Wikidata QIDs for every GLEIF LEI that is not already on a CIK item.
    have = {x for xs in wd["cik_items"]["leis"] for x in xs}
    lei_items, _ = wikidata.items_for_leis(wd_client, sorted(set(g["entities"]["lei"]) - have))

    sec_ids = pd.DataFrame([c.identity for c in s["companies"]])
    cik_items = wd["cik_items"].copy()
    lei_items_rows = lei_items.rename(columns={"ciks": "cik_list"}).copy()
    lei_items_rows["leis"] = lei_items_rows["lei"].map(lambda x: [x])
    lei_items_rows["cik"] = lei_items_rows["cik_list"].map(lambda xs: xs[0] if xs else "")
    lei_items_rows["exchanges"] = [[] for _ in range(len(lei_items_rows))]
    lei_items_rows["countries"] = [[] for _ in range(len(lei_items_rows))]
    lei_items_rows["parents"] = [[] for _ in range(len(lei_items_rows))]
    cik_items["origin"] = "cik_query"
    lei_items_rows["origin"] = "lei_lookup"
    wd_items = pd.concat(
        [
            cik_items[
                [
                    "qid",
                    "label",
                    "cik",
                    "leis",
                    "websites",
                    "exchanges",
                    "countries",
                    "parents",
                    "origin",
                ]
            ],
            lei_items_rows[
                [
                    "qid",
                    "label",
                    "cik",
                    "leis",
                    "websites",
                    "exchanges",
                    "countries",
                    "parents",
                    "origin",
                ]
            ],
        ],
        ignore_index=True,
    )

    bad_cik, bad_lei, bad_qid = blocked_ids(wd_items, sec_ids, g["entities"], g["relationships"])
    log(f"excluded: {len(bad_cik)} CIKs, {len(bad_lei)} LEIs, {len(bad_qid)} QIDs")

    wd_items = wd_items[
        ~wd_items["qid"].isin(bad_qid)
        & ~wd_items["cik"].isin(bad_cik)
        & ~wd_items["leis"].map(lambda xs: bool(set(xs) & bad_lei))
    ]
    companies = [c for c in s["companies"] if c.identity["cik"] not in bad_cik]
    sec_ids = sec_ids[~sec_ids["cik"].isin(bad_cik)]
    g_ents = g["entities"][~g["entities"]["lei"].isin(bad_lei)]
    g_rels = g["relationships"][
        ~g["relationships"]["child_lei"].isin(bad_lei)
        & ~g["relationships"]["parent_lei"].isin(bad_lei)
    ]

    filings = pd.concat([c.filings for c in companies], ignore_index=True)[FILINGS_COLUMNS]
    events = pd.concat([c.events for c in companies], ignore_index=True)[COLUMNS["events"]]
    fact_frames = [c.facts for c in companies if len(c.facts)]
    facts = pd.concat(fact_frames, ignore_index=True)[COLUMNS["facts"]]
    sec_ids = sec_ids.assign(
        companyfacts_status=[c.companyfacts_status for c in companies],
        pages_fetched=[json.dumps(c.pages_fetched) for c in companies],
    )

    PUBLIC.mkdir(parents=True, exist_ok=True)
    wd_out = wd_items.assign(
        leis=wd_items["leis"].map(json.dumps),
        websites=wd_items["websites"].map(json.dumps),
        exchanges=wd_items["exchanges"].map(json.dumps),
        countries=wd_items["countries"].map(json.dumps),
        parents=wd_items["parents"].map(json.dumps),
    ).sort_values(["qid", "cik", "origin"], kind="stable")
    g_out = g_ents.assign(other_names=g_ents["other_names"].map(json.dumps)).sort_values("lei")
    tables = {
        "wikidata": wd_out,
        "sec_companies": sec_ids.sort_values("cik"),
        "sec_filings": filings.sort_values(["cik", "filing_date", "accession"], kind="stable"),
        "sec_events": events.sort_values(
            ["entity_id", "known_at", "accession", "item_code"], kind="stable"
        ),
        "sec_facts": facts.sort_values(
            ["entity_id", "attribute", "period_end", "accession"], kind="stable"
        ),
        "gleif_entities": g_out,
        "gleif_relationships": g_rels.sort_values(["child_lei", "relationship_type"]),
    }
    for key, df in tables.items():
        write_parquet(df, PUBLIC / FILES[key])
    tick = s["ticker_file"]
    if tick is not None:
        tick = tick[~tick["cik"].isin(bad_cik) & ~tick["title"].map(is_blocked_name)]
        tick = tick.sort_values(["cik", "ticker"], kind="stable").reset_index(drop=True)
        write_parquet(tick, PUBLIC / TICKERS_FILE)

    universe_tokens = set()
    for name in list(sec_ids["name"]) + list(wd_out["label"]) + list(g_out["legal_name"]):
        universe_tokens.update(str(name).lower().split())
    no_match = vet_fabricated_names(g_client, universe_tokens)
    SYNTH.mkdir(parents=True, exist_ok=True)
    no_match.assign(is_synthetic=True).to_csv(SYNTH / NO_MATCH_FILE, index=False)

    def at(df: pd.DataFrame, col: str) -> str | None:
        return None if df.empty else str(pd.to_datetime(df[col]).max())

    manifest = {
        "seed": SEED,
        "wikidata": {
            "properties_checked": wd["properties"],
            "cik_items_retrieved_at": str(wd["cik_items_at"]),
            "listed_nonus_retrieved_at": str(wd["listed_nonus_at"]),
            "cik_item_rows": int(len(wd["cik_items"])),
        },
        "sec": {
            "ticker_file_url": sec.TICKER_FILE_URL,
            "ticker_file_outcome": s["ticker_file_outcome"],
            "ticker_file_retrieved_at": None
            if s["ticker_file"] is None
            else str(s["ticker_file"]["retrieved_at"].max()),
            "pool_requested": len(pool),
            "pool_missing_submissions": s["missing"],
            "companies_written": int(len(sec_ids)),
            "latest_retrieved_at": at(sec_ids, "retrieved_at"),
        },
        "gleif": {
            "countries": list(GLEIF_COUNTRIES),
            "us_anchor_leis": g["us_anchors"],
            "nonus_anchor_leis": g["nonus_anchors"],
            "entities_written": int(len(g_out)),
            "relationships_written": int(len(g_rels)),
        },
        "excluded_counts": {"cik": len(bad_cik), "lei": len(bad_lei), "qid": len(bad_qid)},
        "files": {
            name: {"rows": int(len(tables[k])), "sha256": sha256_file(PUBLIC / name)}
            for k, name in FILES.items()
        },
    }
    if (PUBLIC / TICKERS_FILE).exists():
        manifest["files"][TICKERS_FILE] = {
            "rows": int(len(pd.read_parquet(PUBLIC / TICKERS_FILE))),
            "sha256": sha256_file(PUBLIC / TICKERS_FILE),
        }
    (PUBLIC / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    log(
        "requests this run: "
        f"wikidata {wd_client.network_requests}, sec {sec_client.network_requests}, "
        f"gleif {g_client.network_requests}"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="refetch instead of using the cache")
    args = ap.parse_args(argv)
    build(refresh=args.refresh)
    return 0


__all__ = [
    "FILES",
    "NO_MATCH_FILE",
    "TICKERS_FILE",
    "blocked_ids",
    "build",
    "cik10",
    "entity_id_for_cik",
]

if __name__ == "__main__":
    raise SystemExit(main())
