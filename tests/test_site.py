"""site/index.html: static, offline, labeled, and rebuilt exactly from committed outputs."""

from __future__ import annotations

import re

from territory.evaluate.evaluate import evaluate
from territory.report.render import TABLE_ROWS, render
from territory.results import results_generated, results_sha

from repo_files import REPO

SITE = REPO / "site" / "index.html"


def test_site_rerenders_identically() -> None:
    text = (REPO / "RESULTS.md").read_text("utf-8")
    html = render(evaluate(), results_sha(text), results_generated(text))
    assert html == SITE.read_text("utf-8")


def test_site_is_offline_and_labeled() -> None:
    html = SITE.read_text("utf-8")
    assert not re.search(r"<script[^>]+src=", html), "external script"
    assert not re.search(r"<link[^>]+stylesheet", html), "external stylesheet"
    assert "@import" not in html
    for label in ("SYNTHETIC", "NOT A CLAIM", "MEASURED"):
        assert label in html, label
    assert 'aria-pressed="false"' in html  # the seller/ops toggle starts on the seller view


def test_site_table_and_cards() -> None:
    html = SITE.read_text("utf-8")
    assert html.count('<tr class="acct') == TABLE_ROWS
    assert "Verify before quoting" in html
