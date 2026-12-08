"""Name normalization and field normalizers."""

from __future__ import annotations

import re

from hypothesis import given
from hypothesis import strategies as st

import territory.text as text_module
from territory.text import (
    EXCLUDED_SHA256,
    clean,
    country_iso2,
    initials,
    normalize_name,
    sha256_text,
    skeleton,
    website_domain,
    word_tokens,
)

EM, EN = chr(0x2014), chr(0x2013)


def test_normalize_name_drops_legal_form_and_punctuation() -> None:
    assert normalize_name("The Procter & Gamble Company") == "procter gamble"
    assert normalize_name("Societe  Generale S.A.") == "societe generale"
    assert normalize_name("Inc.") == "inc"  # filler-only names keep their tokens
    assert normalize_name("Acme Widgets L.L.C.") == "acme widgets"
    assert normalize_name("C.H. Robinson Worldwide") == "ch robinson worldwide"


def test_initials_and_skeleton() -> None:
    assert initials("Texas Instruments Inc") == "ti"
    assert initials("IBM") == "ibm"
    assert skeleton("caterpillar") == skeleton("caterpilar") == "ctrp"
    assert skeleton("") == ""


def test_country_and_domain() -> None:
    assert country_iso2("United Kingdom") == "GB"
    assert country_iso2("U.S.A.") == "US"
    assert country_iso2("de") == "DE"
    assert country_iso2("") is None
    assert country_iso2("Atlantis Republic") is None
    assert website_domain("https://www.cat.com/en/home") == "cat.com"
    assert website_domain("WWW.Example.co.uk:443") == "example.co.uk"
    assert website_domain("not a domain") is None


def test_clean_replaces_long_dashes() -> None:
    assert clean(f"a {EM} b {EN} c") == "a - b - c"


def test_excluded_company_matching_is_token_based(monkeypatch) -> None:
    # The excluded names are stored only as digests, so the matcher is checked with planted
    # digests of harmless names: one word and two words, as `word_tokens` normalizes them.
    planted = frozenset({sha256_text("acme widgets"), sha256_text("zorblat")})
    monkeypatch.setattr(text_module, "EXCLUDED_SHA256", planted)
    assert text_module.has_excluded_company("ACME Widgets, L.L.C.")
    assert text_module.has_excluded_company("The Acme-Widgets Company")
    assert text_module.has_excluded_company("Zorblat GmbH")
    assert text_module.has_excluded_company("Z\u00f6rblat Holdings")  # accents folded
    assert text_module.is_blocked_name("zorblat partner")
    assert not text_module.has_excluded_company("Zorblatish Widgets")  # longer token
    assert not text_module.has_excluded_company("Acme Precision Widgets")  # not adjacent
    assert not text_module.has_excluded_company("")


def test_excluded_digests_are_normalized_phrase_hashes() -> None:
    # 8 companies plus 7 subsidiaries, each a sha256 of 1 to 3 normalized tokens.
    assert len(EXCLUDED_SHA256) == 15
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in EXCLUDED_SHA256)
    # A phrase is hashed exactly as the matcher hashes it.
    assert word_tokens(" Acme--Widgets, Inc. ") == ["acme", "widgets", "inc"]


@given(st.text(max_size=60))
def test_clean_never_returns_long_dashes(s: str) -> None:
    out = clean(s)
    assert EM not in out and EN not in out
    assert out == out.strip()


@given(st.text(max_size=60))
def test_normalize_name_is_idempotent_and_ascii(s: str) -> None:
    once = normalize_name(s)
    assert re.fullmatch(r"[a-z0-9 ]*", once)
    assert normalize_name(once) == once
