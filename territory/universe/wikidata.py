"""Wikidata structured data (CC0) through the public SPARQL endpoint.

Property ids were checked against Wikidata itself (`verify_properties`, recorded in
docs/VERIFICATION.md): P5531 Central Index Key, P1278 Legal Entity Identifier, P856 official
website. Requests carry a descriptive User-Agent (override with WIKIDATA_USER_AGENT), are
rate-limited, and are cached under cache/wikidata.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

from territory.config import WIKIDATA_RATE_PER_SECOND
from territory.text import clean
from territory.universe.http import PoliteClient, default_user_agent

API = "https://www.wikidata.org/w/api.php"
SPARQL = "https://query.wikidata.org/sparql"

PROPERTIES = {
    "cik": "P5531",
    "lei": "P1278",
    "website": "P856",
    "ticker": "P249",
    "stock_exchange": "P414",
    "country": "P17",
    "parent_organization": "P749",
    "owned_by": "P127",
}
EXPECTED_LABELS = {
    "P5531": "Central Index Key",
    "P1278": "Legal Entity Identifier",
    "P856": "official website",
}
NYSE, NASDAQ = "Q13677", "Q82059"
COUNTRY_QIDS = {"Q30": "US", "Q145": "GB", "Q183": "DE", "Q142": "FR"}


def make_client(offline: bool | None = None, refresh: bool = False) -> PoliteClient:
    return PoliteClient(
        name="wikidata",
        allowed_hosts=frozenset({"www.wikidata.org", "query.wikidata.org"}),
        rate_per_second=WIKIDATA_RATE_PER_SECOND,
        user_agent=default_user_agent("WIKIDATA_USER_AGENT"),
        offline=offline,
        refresh=refresh,
    )


def verify_properties(client: PoliteClient) -> dict[str, dict[str, str]]:
    ids = "|".join(PROPERTIES.values())
    data, _ = client.get_json(
        API,
        {
            "action": "wbgetentities",
            "ids": ids,
            "props": "labels|datatype",
            "languages": "en",
            "format": "json",
        },
    )
    out = {}
    for pid, ent in sorted(data["entities"].items()):
        out[pid] = {
            "label": ent["labels"]["en"]["value"],
            "datatype": ent.get("datatype", ""),
        }
    return out


def sparql(client: PoliteClient, query: str) -> tuple[list[dict[str, str]], pd.Timestamp]:
    data, at = client.get_json(
        SPARQL,
        body="query=" + _quote(query),
        headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    rows = []
    for b in data["results"]["bindings"]:
        rows.append({k: v.get("value", "") for k, v in b.items()})
    return rows, at


def _quote(s: str) -> str:
    from urllib.parse import quote

    return quote(s, safe="")


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1] if uri else ""


def _split(s: str) -> list[str]:
    return sorted({x for x in (s or "").split("|") if x})


CIK_QUERY = """
SELECT ?item ?itemLabel ?cik
  (GROUP_CONCAT(DISTINCT ?lei; separator="|") AS ?leis)
  (GROUP_CONCAT(DISTINCT STR(?website); separator="|") AS ?websites)
  (GROUP_CONCAT(DISTINCT STR(?exchange); separator="|") AS ?exchanges)
  (GROUP_CONCAT(DISTINCT STR(?country); separator="|") AS ?countries)
  (GROUP_CONCAT(DISTINCT STR(?parent); separator="|") AS ?parents)
WHERE {
  ?item wdt:P5531 ?cik .
  OPTIONAL { ?item wdt:P1278 ?lei }
  OPTIONAL { ?item wdt:P856 ?website }
  OPTIONAL { ?item wdt:P414 ?exchange }
  OPTIONAL { ?item wdt:P17 ?country }
  OPTIONAL { ?item wdt:P749|wdt:P127 ?parent }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
}
GROUP BY ?item ?itemLabel ?cik
"""


def cik_items(client: PoliteClient) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Every Wikidata item that carries a Central Index Key (P5531)."""
    rows, at = sparql(client, CIK_QUERY)
    out = []
    for r in rows:
        cik = "".join(ch for ch in r.get("cik", "") if ch.isdigit())
        if not cik:
            continue
        out.append(
            {
                "qid": _qid(r["item"]),
                "label": clean(r.get("itemLabel", "")),
                "cik": cik.lstrip("0").zfill(10),
                "leis": _split(r.get("leis", "")),
                "websites": _split(r.get("websites", "")),
                "exchanges": [_qid(x) for x in _split(r.get("exchanges", ""))],
                "countries": [_qid(x) for x in _split(r.get("countries", ""))],
                "parents": [_qid(x) for x in _split(r.get("parents", ""))],
            }
        )
    df = pd.DataFrame(out).sort_values(["cik", "qid"], kind="stable").reset_index(drop=True)
    return df, at


LISTED_LEI_QUERY = """
SELECT ?item ?itemLabel ?country
  (GROUP_CONCAT(DISTINCT ?lei; separator="|") AS ?leis)
  (GROUP_CONCAT(DISTINCT STR(?website); separator="|") AS ?websites)
  (GROUP_CONCAT(DISTINCT STR(?parent); separator="|") AS ?parents)
WHERE {
  VALUES ?country { %s }
  ?item wdt:P1278 ?lei ; wdt:P17 ?country ; wdt:P414 ?exchange .
  OPTIONAL { ?item wdt:P856 ?website }
  OPTIONAL { ?item wdt:P749|wdt:P127 ?parent }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
}
GROUP BY ?item ?itemLabel ?country
"""


def listed_items_with_lei(
    client: PoliteClient, country_qids: Sequence[str]
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Listed companies (P414 present) with an LEI in the given countries."""
    values = " ".join(f"wd:{q}" for q in country_qids)
    rows, at = sparql(client, LISTED_LEI_QUERY % values)
    out = [
        {
            "qid": _qid(r["item"]),
            "label": clean(r.get("itemLabel", "")),
            "country_qid": _qid(r.get("country", "")),
            "leis": _split(r.get("leis", "")),
            "websites": _split(r.get("websites", "")),
            "parents": [_qid(x) for x in _split(r.get("parents", ""))],
        }
        for r in rows
    ]
    df = pd.DataFrame(out).sort_values("qid", kind="stable").reset_index(drop=True)
    return df, at


LEI_LOOKUP_QUERY = """
SELECT ?item ?itemLabel ?lei
  (GROUP_CONCAT(DISTINCT STR(?website); separator="|") AS ?websites)
  (GROUP_CONCAT(DISTINCT ?cik; separator="|") AS ?ciks)
WHERE {
  VALUES ?lei { %s }
  ?item wdt:P1278 ?lei .
  OPTIONAL { ?item wdt:P856 ?website }
  OPTIONAL { ?item wdt:P5531 ?cik }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
}
GROUP BY ?item ?itemLabel ?lei
"""


def items_for_leis(
    client: PoliteClient, leis: Iterable[str], batch: int = 250
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Wikidata items carrying any of the given LEIs."""
    leis = sorted(set(leis))
    out: list[dict] = []
    last_at = None
    for i in range(0, len(leis), batch):
        chunk = leis[i : i + batch]
        values = " ".join(f'"{x}"' for x in chunk)
        rows, last_at = sparql(client, LEI_LOOKUP_QUERY % values)
        for r in rows:
            out.append(
                {
                    "qid": _qid(r["item"]),
                    "label": clean(r.get("itemLabel", "")),
                    "lei": r.get("lei", ""),
                    "websites": _split(r.get("websites", "")),
                    "ciks": [c.lstrip("0").zfill(10) for c in _split(r.get("ciks", ""))],
                }
            )
    cols = ["qid", "label", "lei", "websites", "ciks"]
    df = pd.DataFrame(out, columns=cols)
    df = df.sort_values(["lei", "qid"], kind="stable").reset_index(drop=True)
    return df, last_at
