"""Text hygiene and name normalization shared by the universe build, the generator, and the
resolver.

- `clean`: strips the two long dash characters this repository never stores (written as
  escapes) and normalizes whitespace.
- `is_blocked_name`: True for a name that must never enter the repository: a fixed set of
  excluded companies and a short list of phrases. Both are stored only as sha256 digests.
- `normalize_name`, `name_tokens`, `initials`, `skeleton`: matching keys.
- `country_iso2`, `website_domain`: field normalizers.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

DASHES = ("\u2014", "\u2013")

# Companies excluded by project policy from every demo universe and every synthetic list,
# together with well-known subsidiaries whose names do not carry the parent's name. Stored
# only as sha256 digests of the name's word tokens joined by one space (the form
# `word_tokens` gives: ASCII, lowercase, punctuation dropped), so the names are not written
# in this repository. `has_excluded_company` hashes every run of one to three tokens of a
# name and looks it up here.
EXCLUDED_SHA256 = frozenset(
    {
    }
)

# sha256 of lowercase phrases that must never appear in this repository, stored as digests
# so the phrases are not written here.
BLOCKED_SHA256 = frozenset(
    {
    }
)

MAX_PHRASE_TOKENS = 3


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def ascii_fold(s: str) -> str:
    """Strip accents: 'Société Générale' becomes 'Societe Generale'."""
    decomposed = unicodedata.normalize("NFKD", s)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def clean(s: object) -> str:
    """Whitespace-normalized text with long dashes replaced by a hyphen."""
    if s is None:
        return ""
    text = str(s)
    for d in DASHES:
        text = text.replace(d, "-")
    return re.sub(r"\s+", " ", text).strip()


def word_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", ascii_fold(s).lower())


def has_hashed_phrase(s: str, digests: frozenset[str]) -> bool:
    """True when a run of 1 to MAX_PHRASE_TOKENS word tokens of `s` hashes into `digests`.

    Token-based: "Acme Widgets, LLC" holds the phrase "acme widgets", but "Acmeish Widgets"
    does not hold "acme"."""
    tokens = word_tokens(s)
    for n in range(1, MAX_PHRASE_TOKENS + 1):
        for i in range(len(tokens) - n + 1):
            if sha256_text(" ".join(tokens[i : i + n])) in digests:
                return True
    return False


def has_blocked_phrase(s: str) -> bool:
    return has_hashed_phrase(s, BLOCKED_SHA256)


def has_excluded_company(s: str) -> bool:
    return has_hashed_phrase(s, EXCLUDED_SHA256)


def is_blocked_name(s: str) -> bool:
    return has_blocked_phrase(s) or has_excluded_company(s)


# Legal-form and filler tokens removed before comparing names. Order does not matter.
LEGAL_SUFFIXES = frozenset(
    [
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "cos",
        "companies",
        "ltd",
        "limited",
        "llc",
        "plc",
        "lp",
        "llp",
        "ag",
        "gmbh",
        "mbh",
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
        "ab",
        "asa",
        "oyj",
        "spa",
        "srl",
        "the",
        "and",
        "of",
        "de",
        "du",
        "des",
        "la",
        "le",
        "et",
        "cie",
        "holding",
        "holdings",
        "group",
    ]
)
_DOTTED = re.compile(r"(?<![a-z0-9])[a-z](?:\.[a-z])+\.?(?![a-z0-9])")


def collapse_dotted(lower_text: str) -> str:
    """Dotted abbreviations become one token: "s.a." gives "sa", "n.v." gives "nv"."""
    return _DOTTED.sub(lambda m: m.group(0).replace(".", ""), lower_text)


def normalize_name(s: str) -> str:
    """Lowercase ASCII name without punctuation or legal-form tokens.

    'The Procter & Gamble Company' becomes 'procter gamble'.
    """
    text = ascii_fold(clean(s)).lower().replace("&", " and ")
    text = collapse_dotted(text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    tokens = [t for t in text.split() if t not in LEGAL_SUFFIXES]
    if not tokens:  # a name made only of filler words keeps them
        tokens = text.split()
    return " ".join(tokens)


def name_tokens(s: str) -> list[str]:
    return sorted(set(normalize_name(s).split()))


def initials(s: str) -> str:
    """First letters of the normalized name tokens; short all-caps input is kept as is.

    'Texas Instruments Inc' gives 'ti'; 'IBM' gives 'ibm'.
    """
    raw = clean(s)
    compact = re.sub(r"[^A-Za-z0-9]", "", raw)
    if raw.isupper() and 1 <= len(compact) <= 5 and " " not in raw.strip():
        return compact.lower()
    toks = normalize_name(raw).split()
    return "".join(t[0] for t in toks)


_VOWELS = set("aeiou")


def skeleton(token: str) -> str:
    """A typo-tolerant blocking key: first letter, then consonants without repeats, 4 chars.

    'caterpillar' and 'caterpilar' both give 'ctrp'.
    """
    if not token:
        return ""
    out = [token[0]]
    for ch in token[1:]:
        if ch in _VOWELS or not ch.isalpha():
            continue
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)[:4]


COUNTRY_ALIASES = {
    "us": "US",
    "usa": "US",
    "u s": "US",
    "u s a": "US",
    "united states": "US",
    "united states of america": "US",
    "america": "US",
    "gb": "GB",
    "uk": "GB",
    "u k": "GB",
    "united kingdom": "GB",
    "great britain": "GB",
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "de": "DE",
    "germany": "DE",
    "deutschland": "DE",
    "fr": "FR",
    "france": "FR",
    "ca": "CA",
    "canada": "CA",
    "ie": "IE",
    "ireland": "IE",
    "nl": "NL",
    "netherlands": "NL",
    "ch": "CH",
    "switzerland": "CH",
    "lu": "LU",
    "luxembourg": "LU",
    "jp": "JP",
    "japan": "JP",
    "bm": "BM",
    "bermuda": "BM",
}


def country_iso2(s: object) -> str | None:
    if s is None:
        return None
    key = re.sub(r"[^a-z]+", " ", ascii_fold(str(s)).lower()).strip()
    if not key:
        return None
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]
    if len(key) == 2 and key.isalpha():
        return key.upper()
    return None


def website_domain(s: object) -> str | None:
    """Host name without scheme, 'www.', port, or path: 'https://www.cat.com/en' gives 'cat.com'."""
    if s is None:
        return None
    text = clean(s).lower()
    if not text:
        return None
    text = re.sub(r"^[a-z][a-z0-9+.-]*://", "", text)
    host = re.split(r"[/?#:]", text, maxsplit=1)[0].strip(".")
    if host.startswith("www."):
        host = host[4:]
    if "." not in host or not re.fullmatch(r"[a-z0-9.-]+", host):
        return None
    return host


def normalize_city(s: object) -> str | None:
    if s is None:
        return None
    text = re.sub(r"[^a-z0-9]+", " ", ascii_fold(clean(s)).lower()).strip()
    return text or None
