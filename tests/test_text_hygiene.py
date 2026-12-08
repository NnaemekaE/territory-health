"""Repository-wide text rules: no long dashes, no blocked phrases, no excluded companies in
data, in any tracked file (text files directly, Parquet files through their string columns)."""

from __future__ import annotations

import re

import pandas as pd
import pyarrow.parquet as pq

import territory.text as text_module
from territory.text import BLOCKED_SHA256, has_blocked_phrase, has_excluded_company, sha256_text

from repo_files import REPO, repo_files, text_files

DASHES = ("\u2014", "\u2013")  # em dash, en dash (written as escapes)


def test_files_are_listed() -> None:
    names = {p.relative_to(REPO).as_posix() for p, _ in text_files()}
    assert "README.md" in names and "pyproject.toml" in names


def test_no_em_or_en_dashes() -> None:
    bad = []
    for path, text in text_files():
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(d in line for d in DASHES):
                bad.append(f"{path.relative_to(REPO)}:{lineno}")
    assert not bad, f"U+2014 or U+2013 found in: {bad[:20]}"


def test_no_blocked_phrases_in_text_files() -> None:
    bad = [str(p.relative_to(REPO)) for p, text in text_files() if has_blocked_phrase(text)]
    assert not bad, f"blocked phrase found in: {bad[:20]}"


def test_hash_check_detects_a_planted_phrase(monkeypatch) -> None:
    # Guard against a broken scanner: plant the hash of a harmless phrase and find it.
    assert len(BLOCKED_SHA256) == 9
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in BLOCKED_SHA256)
    planted = frozenset({sha256_text("planted test phrase")})
    monkeypatch.setattr(text_module, "BLOCKED_SHA256", planted)
    assert text_module.has_blocked_phrase("A Planted, Test-Phrase here")
    assert not text_module.has_blocked_phrase("a different phrase")


def _parquet_strings(path) -> list[str]:
    table = pq.read_table(path)
    out: list[str] = []
    for name in table.column_names:
        col = table.column(name).to_pandas()
        if col.dtype == object or str(col.dtype).startswith(("str", "string")):
            out.extend(str(v) for v in col.dropna().tolist())
    return out


def test_parquet_strings_are_clean() -> None:
    bad = []
    for p in repo_files():
        if p.suffix != ".parquet":
            continue
        for s in _parquet_strings(p):
            if any(d in s for d in DASHES) or has_blocked_phrase(s) or has_excluded_company(s):
                bad.append(f"{p.relative_to(REPO)}: {s[:60]!r}")
                break
    assert not bad, f"bad strings in Parquet files: {bad}"


def test_filter_removes_excluded_companies_from_the_raw_sec_file() -> None:
    # The excluded names are not written in this repository, so this check runs where the raw
    # SEC ticker file is cached (after `make data`) and is skipped elsewhere: the filter must
    # flag real registrant titles in the raw file, and none of them may reach the universe.
    import pytest

    from territory.universe import sec
    from territory.universe.unify import load_universe

    # Offline: a cache miss comes back as a refusal, never as a request.
    outcome, tick = sec.try_ticker_file(sec.make_client(offline=True))
    if tick is None:
        pytest.skip(f"raw SEC ticker file not cached (run `make data`): {outcome[:60]}")
    # Counts only: an assertion message must never print the names.
    flagged = tick[tick["title"].map(has_excluded_company)]
    n_flagged = int(len(flagged))
    assert n_flagged >= 2, "the hashed filter no longer flags the excluded registrants"
    uni = load_universe()
    n_leaked = len(set(flagged["cik"]) & set(uni["cik"].dropna()))
    assert n_leaked == 0
    assert int(uni["name"].map(has_excluded_company).sum()) == 0


def test_no_excluded_company_in_data_or_site() -> None:
    bad = []
    for path, text in text_files():
        rel = path.relative_to(REPO).as_posix()
        if not rel.startswith(("data/", "exports/", "site/")):
            continue
        if has_excluded_company(text):
            bad.append(rel)
    assert not bad, f"excluded company name found in: {bad}"


def test_no_personal_contact_in_user_agents() -> None:
    for path, text in text_files():
        if path.suffix != ".py":
            continue
        for m in re.finditer(r"research prototype[^\"']*", text):
            assert "@" not in m.group(0), path


def test_synthetic_files_are_labeled() -> None:
    for p in repo_files():
        rel = p.relative_to(REPO).as_posix()
        if rel.startswith("data/SYNTHETIC/") and p.suffix == ".csv":
            assert "SYNTHETIC" in p.name, rel
            df = pd.read_csv(p)
            assert "is_synthetic" in df.columns, rel
