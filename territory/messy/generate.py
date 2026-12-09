"""Generate the SYNTHETIC 200-row messy territory list from real public records.

Every row starts from a real record in the candidate universe (or from a vetted fabricated
name for the no-match class) and is perturbed by seeded rules. Because the generator knows
which record each row came from, the labels (CIK, LEI, QID, or none, plus the true buying
entity) are known by construction. Nobody hand-annotated them.

Eight difficulty classes, 25 rows each in the main list (15 each in the evaluation list):

- exact_legal_name: an SEC registrant name, unchanged.
- ticker_or_abbreviation: the SEC ticker, or the initials of the name (3 to 2).
- typo: an SEC or GLEIF name (3 to 2) with 1 or 2 character edits and a case change.
- subsidiary: a GLEIF child of an anchor group; case change, legal form trimmed.
- private_with_lei: a GLEIF US entity with no SEC filer link; case change, legal form
  trimmed.
- non_us: a GLEIF GB, DE, or FR entity; accents folded, legal form shortened.
- duplicate_or_parent_child: a second surface form of a listed entity, or the parent of a
  subsidiary row.
- no_public_match: a fabricated name absent from GLEIF and the universe.

Only real names appear, as strings; no relationship between any company and this project is
implied. Excluded companies were removed from the universe before generation.

Two lists come from this generator:

- The main list (seed SEED, 25 rows per class, row ids R001...): split by buying entity into
  `train` (fits the matcher, the threshold, and the badge cutoffs) and `development`. The
  development rows were scored more than once while the matcher was built, so they are not
  a clean test.
- The evaluation list (seed EVALUATION_SEED, 15 rows per class, row ids E001...): drawn after
  every entity, buying entity, Wikidata item, and fabricated name of the main list is
  excluded, so no row shares a company with the main list. It is used for no decision; the
  pipeline scores it with the committed model and never reads its labels.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from territory.config import (
    DIFFICULTY_CLASSES,
    EVALUATION_ROWS_PER_CLASS,
    EVALUATION_SEED,
    PUBLIC,
    ROWS_PER_CLASS,
    SEED,
    SYNTH,
    TRAIN_SHARE,
)
from territory.text import ascii_fold, clean, collapse_dotted, is_blocked_name, normalize_name
from territory.universe.build import FILES, NO_MATCH_FILE
from territory.universe.unify import load_universe

MESSY_FILE = "territory_messy_200_SYNTHETIC.csv"
LABELS_FILE = "labels_SYNTHETIC.csv"
PRIORITY_FILE = "account_priority_SYNTHETIC.csv"
EVAL_MESSY_FILE = "evaluation_messy_SYNTHETIC.csv"
EVAL_LABELS_FILE = "evaluation_labels_SYNTHETIC.csv"
LABEL_ORIGIN = "known by construction, not hand-annotated"
TRAIN, DEVELOPMENT, EVALUATION = "train", "development", "evaluation"

MESSY_COLUMNS = ["row_id", "account_name", "website", "city", "country", "lei", "is_synthetic"]
LABEL_COLUMNS = [
    "row_id",
    "difficulty_class",
    "true_entity_id",
    "true_cik",
    "true_lei",
    "true_qid",
    "true_buying_entity_id",
    "pair_row_id",
    "source_field",
    "perturbation",
    "split",
    "label_origin",
    "is_synthetic",
]

KEYBOARD = {
    "a": "qsz",
    "b": "vn",
    "c": "xv",
    "d": "sf",
    "e": "wr",
    "f": "dg",
    "g": "fh",
    "h": "gj",
    "i": "uo",
    "j": "hk",
    "k": "jl",
    "l": "k",
    "m": "n",
    "n": "bm",
    "o": "ip",
    "p": "o",
    "q": "w",
    "r": "et",
    "s": "ad",
    "t": "ry",
    "u": "yi",
    "v": "cb",
    "w": "qe",
    "x": "zc",
    "y": "tu",
    "z": "x",
}

LONG_FORMS = (
    (r"\baktiengesellschaft\b", "AG"),
    (r"\bgesellschaft mit beschr\w* haftung\b", "GmbH"),
    (r"\bsociete anonyme\b", "SA"),
    (r"\bsociete par actions simplifiee\b", "SAS"),
    (r"\bpublic limited company\b", "PLC"),
    (r"\blimited\b", "Ltd"),
    (r"\bincorporated\b", "Inc"),
    (r"\bcorporation\b", "Corp"),
)
SHORT_FORMS = frozenset(
    [
        "inc",
        "corp",
        "co",
        "ltd",
        "llc",
        "plc",
        "ag",
        "gmbh",
        "sa",
        "sas",
        "se",
        "nv",
        "bv",
        "lp",
        "llp",
        "kg",
        "sarl",
        "spa",
        "srl",
    ]
)

COUNTRY_STYLES = {
    "US": ("US", "USA", "United States", "U.S."),
    "GB": ("UK", "United Kingdom", "GB", "England"),
    "DE": ("Germany", "DE", "Deutschland"),
    "FR": ("France", "FR"),
}


# ---------------------------------------------------------------- string perturbations


def crm_case(name: str) -> str:
    """Title case, keeping short legal forms and short all-caps tokens upper case."""
    out = []
    for tok in name.split():
        bare = re.sub(r"[^A-Za-z]", "", tok).lower()
        if bare in SHORT_FORMS and bare not in {"co"}:
            out.append(tok.upper() if bare not in {"gmbh", "ltd", "corp", "inc"} else tok.title())
        elif len(bare) <= 3 and tok.isupper() and bare not in {"the", "and", "of"}:
            out.append(tok)
        else:
            out.append(tok.capitalize() if tok.isupper() or tok.islower() else tok)
    return " ".join(out)


def shorten_legal_form(name: str) -> str:
    text = ascii_fold(name)
    for pat, rep in LONG_FORMS:
        text = re.sub(pat, rep, text, flags=re.I)
    return clean(text)


def drop_legal_form(name: str) -> str:
    toks = name.split()
    while len(toks) > 1 and re.sub(r"[^a-z]", "", toks[-1].lower()) in SHORT_FORMS:
        toks.pop()
    return " ".join(toks).rstrip(",")


def typo(name: str, rng: np.random.Generator) -> tuple[str, str]:
    """Apply one or two character edits inside tokens of 5 or more letters."""
    toks = name.split()
    idxs = [i for i, t in enumerate(toks) if len(re.sub(r"[^A-Za-z]", "", t)) >= 5]
    if not idxs:
        idxs = [max(range(len(toks)), key=lambda i: len(toks[i]))]
    edits = []
    n_edits = 2 if rng.random() < 0.3 else 1
    for _ in range(n_edits):
        i = int(rng.choice(idxs))
        t = toks[i]
        if len(t) < 3:
            continue
        pos = int(rng.integers(1, len(t) - 1))
        op = str(rng.choice(["delete", "transpose", "substitute", "double"]))
        ch = t[pos]
        if op == "delete":
            t = t[:pos] + t[pos + 1 :]
        elif op == "transpose" and pos + 1 < len(t):
            t = t[:pos] + t[pos + 1] + t[pos] + t[pos + 2 :]
        elif op == "substitute" and ch.lower() in KEYBOARD:
            sub = str(rng.choice(list(KEYBOARD[ch.lower()])))
            t = t[:pos] + (sub.upper() if ch.isupper() else sub) + t[pos + 1 :]
        else:
            op = "double"
            t = t[:pos] + ch + t[pos:]
        toks[i] = t
        edits.append(f"{op}@{i}.{pos}")
    out = " ".join(toks)
    style = str(rng.choice(["crm_case", "lower", "as_is"]))
    if style == "crm_case":
        out = crm_case(out)
    elif style == "lower":
        out = out.lower()
    return out, f"typo {'+'.join(edits)}; case {style}"


def abbreviation(name: str) -> str | None:
    toks = normalize_name(name).split()
    if len(toks) < 2:
        return None
    ab = "".join(t[0] for t in toks).upper()
    return ab if 2 <= len(ab) <= 5 else None


def website_style(domain: str, rng: np.random.Generator) -> str:
    style = int(rng.integers(4))
    return [f"www.{domain}", f"https://www.{domain}/", f"https://{domain}", domain][style]


def country_style(iso2: str | None, rng: np.random.Generator) -> str:
    if not iso2:
        return ""
    styles = COUNTRY_STYLES.get(iso2, (iso2,))
    return str(styles[int(rng.integers(len(styles)))])


# ---------------------------------------------------------------- pools


def recent_annual_filers(public=PUBLIC) -> set[str]:
    filings = pd.read_parquet(public / FILES["sec_filings"])
    annual = filings[
        filings["form"].isin(["10-K", "20-F", "40-F"])
        & (pd.to_datetime(filings["filing_date"]) >= pd.Timestamp("2025-01-01"))
    ]
    return set(annual["entity_id"])


def usable_name(name: str) -> bool:
    n = clean(name)
    if not (3 <= len(n) <= 70) or is_blocked_name(n):
        return False
    folded = ascii_fold(n)
    if any(ord(c) > 127 for c in folded):
        return False  # non-Latin script
    return len(normalize_name(n)) >= 3


# GLEIF also registers trusts, estates, and other vehicles named after private persons. The
# GLEIF-derived pools keep only names that carry a company legal form and no honorific.
COMPANY_FORMS = frozenset(
    [
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "ltd",
        "limited",
        "llc",
        "plc",
        "lp",
        "llp",
        "ag",
        "gmbh",
        "kg",
        "kgaa",
        "se",
        "sa",
        "sas",
        "sasu",
        "sarl",
        "snc",
        "nv",
        "bv",
        "spa",
        "srl",
        "ab",
        "asa",
        "oyj",
        "ug",
        "ohg",
        "aktiengesellschaft",
    ]
)
HONORIFICS = frozenset(
    ["mr", "mrs", "ms", "miss", "dr", "sir", "dame", "lord", "lady", "herr", "frau", "mme", "mlle"]
)


def company_like(name: str) -> bool:
    text = collapse_dotted(ascii_fold(clean(name)).lower())
    tokens = set(re.findall(r"[a-z0-9]+", text))
    return bool(tokens & COMPANY_FORMS) and not (tokens & HONORIFICS)


@dataclass
class Pools:
    sec_active: pd.DataFrame
    subsidiaries: pd.DataFrame
    private_us: pd.DataFrame
    non_us: pd.DataFrame
    by_id: dict[str, dict[str, Any]]


def build_pools(uni: pd.DataFrame, active: set[str]) -> Pools:
    u = uni[uni["name"].map(usable_name)].copy()
    gleif_ok = u["name"].map(company_like) | u["in_sec_pool"].astype(bool)
    by_id = {r["entity_id"]: r for r in uni.to_dict("records")}
    sec_active = u[
        u["in_sec_pool"]
        & u["entity_id"].isin(active)
        & (u["entity_type"] == "operating")
        & (u["tickers"] != "[]")
        & (u["country"] == "US")
    ]
    parent_ok = u["ultimate_parent_entity_id"].map(lambda p: bool(p) and p in by_id)
    subs = u[
        gleif_ok
        & (u["gleif_role"] == "subsidiary")
        & u["country"].isin(["US", "GB", "DE", "FR"])
        & parent_ok
        & (u["gleif_category"] == "GENERAL")
        & u["cik"].isna()
    ]
    standalone = u["parent_link_kind"].isin(["exception", "none"])
    private_us = u[
        gleif_ok
        & (u["gleif_role"] == "sample_US")
        & u["cik"].isna()
        & standalone
        & (u["country"] == "US")
    ]
    non_us = u[
        gleif_ok
        & u["gleif_role"].isin(["anchor_nonus", "sample_GB", "sample_DE", "sample_FR"])
        & u["country"].isin(["GB", "DE", "FR"])
        & (standalone | (u["gleif_role"] == "anchor_nonus"))
        & u["ultimate_parent_entity_id"].isna()
    ]
    return Pools(sec_active, subs, private_us, non_us, by_id)


# ---------------------------------------------------------------- generation


@dataclass
class Draft:
    difficulty_class: str
    entity: dict[str, Any] | None
    account_name: str
    source_field: str
    perturbation: str
    city: str = ""
    country_iso: str | None = None
    pair_key: str | None = None  # entity_id of the row this row pairs with
    lei_prob: float = 0.0
    allow_website: bool = True


def buying_entity(e: dict[str, Any] | None) -> str | None:
    if e is None:
        return None
    return e["ultimate_parent_entity_id"] or e["entity_id"]


@dataclass(frozen=True)
class Exclusion:
    """What an earlier list already used: entity ids and buying entity ids (each widened to
    every universe entity on the same Wikidata item), and fabricated names."""

    entities: frozenset[str] = frozenset()
    buyers: frozenset[str] = frozenset()
    no_match_names: frozenset[str] = frozenset()


def exclusion_from(labels: pd.DataFrame, messy: pd.DataFrame, uni: pd.DataFrame) -> Exclusion:
    """Everything the rows of an earlier list touched, so a new list shares no company."""
    qid_of = dict(zip(uni["entity_id"], uni["qid"], strict=True))
    by_qid: dict[str, set[str]] = {}
    for eid, q in qid_of.items():
        if isinstance(q, str) and q:
            by_qid.setdefault(q, set()).add(eid)

    def widen(ids: set[str]) -> frozenset[str]:
        out = set(ids)
        for eid in ids:
            q = qid_of.get(eid)
            if isinstance(q, str) and q:
                out |= by_qid[q]
        return frozenset(out)

    ents = {e for e in labels["true_entity_id"] if e}
    buyers = {b for b in labels["true_buying_entity_id"] if b}
    nm = labels["difficulty_class"] == "no_public_match"
    names = set(messy.loc[messy["row_id"].isin(labels.loc[nm, "row_id"]), "account_name"])
    return Exclusion(widen(ents | buyers), widen(buyers | ents), frozenset(names))


class Sampler:
    """Draw entities without reuse of an entity or a buying entity across rows, and without
    anything an earlier list used."""

    def __init__(self, pools: Pools, exclude: Exclusion | None = None) -> None:
        self.pools = pools
        ex = exclude or Exclusion()
        self.used_entities: set[str] = set(ex.entities)
        self.used_buyers: set[str] = set(ex.buyers)

    def take(
        self,
        frame: pd.DataFrame,
        k: int,
        rng: np.random.Generator,
        ok: Callable[[dict[str, Any]], bool] = lambda e: True,
        allow_short: bool = False,
    ) -> list[dict[str, Any]]:
        """k entities in seeded random order. With allow_short, fewer when the pool runs out
        (the evaluation list, after the main list's companies are excluded)."""
        recs = frame.sort_values("entity_id").to_dict("records")
        order = rng.permutation(len(recs))
        out = []
        for i in order:
            e = recs[int(i)]
            b = buying_entity(e)
            if e["entity_id"] in self.used_entities or b in self.used_buyers or not ok(e):
                continue
            out.append(e)
            self.used_entities.add(e["entity_id"])
            self.used_buyers.add(b)
            if len(out) == k:
                break
        if len(out) < k and not allow_short:
            raise ValueError(f"pool too small: wanted {k}, got {len(out)}")
        return out


def _city(e: dict[str, Any]) -> str:
    c = clean(e.get("city") or "")
    return crm_case(c.lower()) if c.isupper() or c.islower() else c


def generate(
    uni: pd.DataFrame,
    active: set[str],
    no_match: pd.DataFrame,
    seed: int = SEED,
    rows_per_class: int = ROWS_PER_CLASS,
    exclude: Exclusion | None = None,
    row_prefix: str = "R",
    split: str | None = None,
):
    """The list, its labels, and an example priority. `split` None splits rows into train and
    development by buying entity; a string puts every row in that split."""
    pools = build_pools(uni, active)
    s = Sampler(pools, exclude)
    drafts: list[Draft] = []
    k = rows_per_class
    # Each class with two sources draws them 3 to 2 (15 and 10 of 25).
    k3 = round(k * 3 / 5)
    k2 = k - k3

    def rng_for(cls: str) -> np.random.Generator:
        return np.random.default_rng([seed, DIFFICULTY_CLASSES.index(cls)])

    # 1. exact legal name
    r = rng_for("exact_legal_name")
    for e in s.take(pools.sec_active, k, r):
        drafts.append(
            Draft("exact_legal_name", e, e["name"], "sec.name", "none", _city(e), e["country"])
        )

    # 2. ticker or abbreviation: tickers, then initialisms (3 to 2)
    r = rng_for("ticker_or_abbreviation")
    for e in s.take(pools.sec_active, k3, r):
        tick = json.loads(e["tickers"])[0]
        drafts.append(
            Draft(
                "ticker_or_abbreviation",
                e,
                tick,
                "sec.tickers[0]",
                "ticker in the name field",
                _city(e),
                e["country"],
            )
        )
    for e in s.take(pools.sec_active, k2, r, ok=lambda e: abbreviation(e["name"]) is not None):
        drafts.append(
            Draft(
                "ticker_or_abbreviation",
                e,
                abbreviation(e["name"]) or "",
                "sec.name",
                "initials of the name",
                _city(e),
                e["country"],
            )
        )

    # 3. typo: SEC names, then GLEIF names (3 to 2)
    r = rng_for("typo")
    for e in s.take(pools.sec_active, k3, r):
        name, how = typo(e["name"], r)
        drafts.append(Draft("typo", e, name, "sec.name", how, _city(e), e["country"]))
    gl_typo_pool = pd.concat([pools.private_us, pools.non_us])
    for e in s.take(gl_typo_pool, k2, r):
        name, how = typo(e["name"], r)
        drafts.append(
            Draft("typo", e, name, "gleif.legal_name", how, _city(e), e["country"], lei_prob=0.05)
        )

    # 4. subsidiary: children of anchors; 3 in 5 whose group parent is an SEC filer. The slice
    # holds few anchor groups, so a list drawn after the main list (exclude given) may run
    # short: the SEC-parent shortfall is drawn from the other groups, and the class keeps
    # whatever the slice still holds.
    r = rng_for("subsidiary")
    sec_parent = pools.subsidiaries["ultimate_parent_entity_id"].str.startswith("cik:")
    short = exclude is not None
    subs = s.take(pools.subsidiaries[sec_parent], k3, r, allow_short=short)
    subs += s.take(pools.subsidiaries[~sec_parent], k - len(subs), r, allow_short=short)
    sub_rows: list[Draft] = []
    for e in subs:
        name = crm_case(e["name"]) if r.random() < 0.6 else e["name"]
        how = "case change" if name != e["name"] else "none"
        if r.random() < 0.3:
            trimmed = drop_legal_form(name)
            if trimmed != name:
                name, how = trimmed, how + "; legal form dropped"
        d = Draft(
            "subsidiary", e, name, "gleif.legal_name", how, _city(e), e["country"], lei_prob=0.1
        )
        drafts.append(d)
        sub_rows.append(d)

    # 5. private company with an LEI
    r = rng_for("private_with_lei")
    for e in s.take(pools.private_us, k, r):
        name = crm_case(e["name"])
        how = "case change"
        if r.random() < 0.5:
            trimmed = drop_legal_form(name)
            if trimmed != name:
                name, how = trimmed, how + "; legal form dropped"
        drafts.append(
            Draft(
                "private_with_lei",
                e,
                name,
                "gleif.legal_name",
                how,
                _city(e),
                e["country"],
                lei_prob=0.4,
            )
        )

    # 6. non-US
    r = rng_for("non_us")
    for e in s.take(pools.non_us, k, r):
        name = shorten_legal_form(e["name"])
        how = "accents folded; legal form shortened" if name != e["name"] else "none"
        if r.random() < 0.6:
            name = crm_case(name)
            how += "; case change"
        drafts.append(
            Draft("non_us", e, name, "gleif.legal_name", how, _city(e), e["country"], lei_prob=0.15)
        )

    # 7. duplicates and parents of subsidiary rows (3 to 2)
    r = rng_for("duplicate_or_parent_child")
    dup_sources = [
        d
        for d in drafts
        if d.difficulty_class in ("exact_legal_name", "ticker_or_abbreviation", "typo", "non_us")
    ]
    order = r.permutation(len(dup_sources))
    n_dup = 0
    for i in order:
        if n_dup == k3:
            break
        src = dup_sources[int(i)]
        e = src.entity
        assert e is not None
        variant = duplicate_variant(e, src.account_name, r)
        if variant is None:
            continue
        name, field, how = variant
        drafts.append(
            Draft(
                "duplicate_or_parent_child",
                e,
                name,
                field,
                how,
                _city(e),
                e["country"],
                pair_key=e["entity_id"],
            )
        )
        n_dup += 1
    if n_dup < k3:
        raise ValueError("not enough duplicate variants")
    with_parent = [d for d in sub_rows if d.entity and d.entity["ultimate_parent_entity_id"]]
    order = r.permutation(len(with_parent))
    n_par = 0
    for i in order:
        if n_par == k2:
            break
        child = with_parent[int(i)].entity
        assert child is not None
        parent = pools.by_id[child["ultimate_parent_entity_id"]]
        if not usable_name(parent["name"]) or not (
            company_like(parent["name"]) or parent["in_sec_pool"]
        ):
            continue
        name = crm_case(parent["name"]) if r.random() < 0.5 else parent["name"]
        drafts.append(
            Draft(
                "duplicate_or_parent_child",
                parent,
                name,
                "universe.name",
                "parent of a subsidiary row",
                _city(parent),
                parent["country"],
                pair_key=child["entity_id"],
            )
        )
        n_par += 1
    if n_par < k2:
        raise ValueError("not enough parent rows")

    # 8. no public match
    r = rng_for("no_public_match")
    if exclude is not None:
        no_match = no_match[~no_match["name"].isin(exclude.no_match_names)]
    nm = no_match.sort_values("name").reset_index(drop=True)
    if len(nm) < k:
        raise ValueError(f"not enough unused no-match names: wanted {k}, got {len(nm)}")
    for i in r.permutation(len(nm))[:k]:
        row = nm.iloc[int(i)]
        drafts.append(
            Draft(
                "no_public_match",
                None,
                row["name"],
                "fabricated",
                "none",
                row["city"],
                row["country"],
                allow_website=False,
            )
        )

    return assemble(drafts, seed, row_prefix, split)


def duplicate_variant(
    e: dict[str, Any], existing: str, rng: np.random.Generator
) -> tuple[str, str, str] | None:
    variants: list[tuple[str, str, str]] = []
    names = json.loads(e["name_variants"])
    for n in names[1:]:
        if usable_name(n) and normalize_name(n) != normalize_name(existing):
            variants.append(
                (
                    crm_case(n) if n.isupper() else n,
                    "universe.name_variants",
                    "another registered or common name",
                )
            )
    short = " ".join(normalize_name(e["name"]).split()[:2])
    if short and short != normalize_name(existing).lower() and len(short) >= 4:
        variants.append((short, "universe.name", "short lower-case form"))
    domains = json.loads(e["website_domains"])
    if domains:
        variants.append((domains[0], "universe.website_domains[0]", "website in the name field"))
    if not variants:
        return None
    return variants[int(rng.integers(len(variants)))]


def assemble(
    drafts: list[Draft], seed: int, row_prefix: str = "R", split: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng([seed, 99])
    order = rng.permutation(len(drafts))
    drafts = [drafts[int(i)] for i in order]
    messy, labels = [], []
    first_row_of_entity: dict[str, str] = {}
    for n, d in enumerate(drafts, 1):
        rid = f"{row_prefix}{n:03d}"
        e = d.entity
        if e is not None:
            first_row_of_entity.setdefault(e["entity_id"], rid)
    for n, d in enumerate(drafts, 1):
        rid = f"{row_prefix}{n:03d}"
        e = d.entity
        website = ""
        if e is not None and d.allow_website:
            domains = json.loads(e["website_domains"])
            if domains and rng.random() < 0.35 and d.account_name != domains[0]:
                website = website_style(domains[0], rng)
        lei = ""
        if e is not None and e.get("lei") and rng.random() < d.lei_prob:
            lei = e["lei"]
        city = d.city if rng.random() < 0.7 else ""
        country = country_style(d.country_iso, rng) if rng.random() < 0.85 else ""
        messy.append(
            {
                "row_id": rid,
                "account_name": clean(d.account_name),
                "website": website,
                "city": clean(city),
                "country": country,
                "lei": lei,
                "is_synthetic": True,
            }
        )
        pair = ""
        if d.pair_key:
            pair = first_row_of_entity.get(d.pair_key, "")
        labels.append(
            {
                "row_id": rid,
                "difficulty_class": d.difficulty_class,
                "true_entity_id": e["entity_id"] if e else "",
                "true_cik": (e.get("cik") or "") if e else "",
                "true_lei": (e.get("lei") or "") if e else "",
                "true_qid": (e.get("qid") or "") if e else "",
                "true_buying_entity_id": buying_entity(e) or "",
                "pair_row_id": pair,
                "source_field": d.source_field,
                "perturbation": d.perturbation,
                "split": "",
                "label_origin": LABEL_ORIGIN,
                "is_synthetic": True,
            }
        )
    messy_df = pd.DataFrame(messy, columns=MESSY_COLUMNS)
    labels_df = pd.DataFrame(labels, columns=LABEL_COLUMNS)
    labels_df["split"] = assign_splits(labels_df, seed) if split is None else split
    priority = pd.DataFrame(
        {
            "row_id": messy_df["row_id"],
            "account_priority": rng.choice([5, 3, 1], size=len(messy_df), p=[0.15, 0.35, 0.5]),
            "is_synthetic": True,
        }
    )
    return messy_df, labels_df, priority


def assign_splits(labels: pd.DataFrame, seed: int) -> list[str]:
    """Split by buying entity so duplicates and parent-child pairs never straddle splits."""
    group = [
        b if b else f"none:{rid}"
        for b, rid in zip(labels["true_buying_entity_id"], labels["row_id"], strict=True)
    ]
    keys = sorted(set(group))
    rng = np.random.default_rng([seed, 7])
    perm = [keys[int(i)] for i in rng.permutation(len(keys))]
    target = round(TRAIN_SHARE * len(labels))
    train: set[str] = set()
    count = 0
    sizes = pd.Series(group).value_counts().to_dict()
    for g in perm:
        if count >= target:
            break
        train.add(g)
        count += sizes[g]
    return [TRAIN if g in train else DEVELOPMENT for g in group]


def generate_evaluation(
    uni: pd.DataFrame,
    active: set[str],
    no_match: pd.DataFrame,
    main_messy: pd.DataFrame,
    main_labels: pd.DataFrame,
    seed: int = EVALUATION_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The evaluation list: same generator, new seed, nothing the main list used."""
    exclude = exclusion_from(main_labels, main_messy, uni)
    messy, labels, _ = generate(
        uni,
        active,
        no_match,
        seed,
        rows_per_class=EVALUATION_ROWS_PER_CLASS,
        exclude=exclude,
        row_prefix="E",
        split=EVALUATION,
    )
    return messy, labels


def write(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    uni = load_universe()
    no_match = pd.read_csv(SYNTH / NO_MATCH_FILE, dtype=str, keep_default_na=False)
    active = recent_annual_filers()
    messy, labels, priority = generate(uni, active, no_match, seed)
    ev_messy, ev_labels = generate_evaluation(uni, active, no_match, messy, labels)
    SYNTH.mkdir(parents=True, exist_ok=True)
    messy.to_csv(SYNTH / MESSY_FILE, index=False)
    labels.to_csv(SYNTH / LABELS_FILE, index=False)
    priority.to_csv(SYNTH / PRIORITY_FILE, index=False)
    ev_messy.to_csv(SYNTH / EVAL_MESSY_FILE, index=False)
    ev_labels.to_csv(SYNTH / EVAL_LABELS_FILE, index=False)
    return messy, labels, priority


def load_messy() -> pd.DataFrame:
    return pd.read_csv(SYNTH / MESSY_FILE, dtype=str, keep_default_na=False)


def load_labels() -> pd.DataFrame:
    return pd.read_csv(SYNTH / LABELS_FILE, dtype=str, keep_default_na=False)


def load_evaluation_messy() -> pd.DataFrame:
    return pd.read_csv(SYNTH / EVAL_MESSY_FILE, dtype=str, keep_default_na=False)


def load_evaluation_labels() -> pd.DataFrame:
    """Read only by territory.evaluate, never by the pipeline."""
    return pd.read_csv(SYNTH / EVAL_LABELS_FILE, dtype=str, keep_default_na=False)


def load_priority(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or SYNTH / PRIORITY_FILE, dtype={"row_id": str})
    return df[["row_id", "account_priority"]]


if __name__ == "__main__":
    m, lab, _ = write()
    print(lab.groupby(["difficulty_class", "split"]).size().unstack(fill_value=0))
    ev = load_evaluation_labels()
    print(ev.groupby(["difficulty_class", "split"]).size().unstack(fill_value=0))
