"""Hard keys: LEI check digits, uniqueness, and precedence."""

from __future__ import annotations

import json

import pandas as pd
from hypothesis import given
from hypothesis import strategies as st

from territory.resolve.keys import hard_key_links, key_path_probabilities, lei_is_valid

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def with_check_digits(prefix18: str) -> str:
    digits = "".join(str(int(c, 36)) for c in prefix18 + "00")
    return prefix18 + f"{98 - int(digits) % 97:02d}"


def test_lei_check_digits() -> None:
    lei = with_check_digits("5493001KJTIIGC8Y1R")
    assert lei_is_valid(lei)
    assert not lei_is_valid(lei[:-1] + ("0" if lei[-1] != "0" else "1"))
    assert not lei_is_valid("TOO-SHORT")
    assert not lei_is_valid(None)


@given(
    st.text(alphabet=ALNUM, min_size=18, max_size=18),
    st.integers(min_value=0, max_value=19),
    st.sampled_from(ALNUM),
)
def test_same_kind_substitution_breaks_the_check(prefix: str, pos: int, ch: str) -> None:
    """ISO 7064 MOD 97-10 catches every digit-for-digit and letter-for-letter substitution.

    A letter expands to two digits before the check, so swapping a digit for a letter shifts
    every later digit, and that case is not guaranteed to be caught. The property is stated
    only where the arithmetic guarantees it.
    """
    lei = with_check_digits(prefix)
    assert lei_is_valid(lei)
    if ch.isdigit() != lei[pos].isdigit():
        return
    mutated = lei[:pos] + ch + lei[pos + 1 :]
    if mutated != lei:
        assert not lei_is_valid(mutated)


def test_a_digit_for_letter_swap_can_pass_the_check() -> None:
    # The counterexample hypothesis found. A valid check alone does not prove a typed LEI is
    # the intended one, which is one reason a hard LEI key must also exist in the universe.
    lei = with_check_digits("JH1590000000000000")
    swapped = lei[:4] + "J" + lei[5:]
    assert swapped != lei
    assert lei_is_valid(lei) and lei_is_valid(swapped)


def _uni() -> pd.DataFrame:
    lei_a = with_check_digits("AAAAAAAAAAAAAAAAAA")
    return pd.DataFrame(
        [
            {
                "entity_id": "cik:1",
                "lei": lei_a,
                "website_domains": json.dumps(["alpha.com"]),
                "tickers": json.dumps(["ALP"]),
            },
            {
                "entity_id": "cik:2",
                "lei": "",
                "website_domains": json.dumps(["shared.com"]),
                "tickers": json.dumps(["BET"]),
            },
            {
                "entity_id": "cik:3",
                "lei": "",
                "website_domains": json.dumps(["shared.com"]),
                "tickers": json.dumps([]),
            },
        ]
    )


def test_hard_keys_unique_hits_and_order() -> None:
    uni = _uni()
    lei_a = uni.loc[0, "lei"]
    left = pd.DataFrame(
        [
            # LEI wins over a domain that points elsewhere.
            {"row_id": "r1", "lei": lei_a, "domain": "shared.com", "ticker": None},
            # An ambiguous domain is skipped; the ticker resolves.
            {"row_id": "r2", "lei": None, "domain": "shared.com", "ticker": "BET"},
            # Only an ambiguous domain: no hard link.
            {"row_id": "r3", "lei": None, "domain": "shared.com", "ticker": None},
            # An invalid LEI is ignored; the domain resolves.
            {"row_id": "r4", "lei": "X" * 20, "domain": "alpha.com", "ticker": None},
        ]
    )
    links = hard_key_links(left, uni).set_index("row_id")
    assert links.loc["r1", "entity_id"] == "cik:1" and links.loc["r1", "key_path"] == "hard:lei"
    assert links.loc["r2", "entity_id"] == "cik:2" and links.loc["r2", "key_path"] == "hard:ticker"
    assert "r3" not in links.index
    assert links.loc["r4", "key_path"] == "hard:domain"


def test_key_path_probability_uses_training_rows_only() -> None:
    links = pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "entity_id": ["e1", "e2", "e3", "e4"],
            "key_path": ["hard:domain"] * 4,
        }
    )
    labels = pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "true_entity_id": ["e1", "e2", "zz", "zz"],
            "split": ["train", "train", "train", "test"],
        }
    )
    p = key_path_probabilities(links, labels)["hard:domain"]
    assert (p["correct"], p["n"]) == (2, 3)
    assert abs(p["probability"] - 3 / 5) < 1e-12
