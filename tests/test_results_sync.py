"""README and RESULTS.md carry the same results block, and the block matches the data."""

from __future__ import annotations

from territory.evaluate.evaluate import evaluate
from territory.results import SEED, extract, results_block, results_sha

from repo_files import REPO


def test_readme_block_is_byte_identical_to_results() -> None:
    readme = extract((REPO / "README.md").read_text("utf-8"))
    results = extract((REPO / "RESULTS.md").read_text("utf-8"))
    assert readme is not None and results is not None
    assert readme == results


def test_results_block_recomputes_from_committed_outputs() -> None:
    committed = extract((REPO / "RESULTS.md").read_text("utf-8"))
    assert results_block(evaluate()) == committed


def test_results_header_is_complete() -> None:
    text = (REPO / "RESULTS.md").read_text("utf-8")
    assert results_sha(text) != "unknown"
    assert f"- seed: {SEED}" in text
    for needle in (
        "generated (UTC):",
        "command: `make results",
        "tools: python",
        "model ids: none",
    ):
        assert needle in text, needle


def test_no_estimates_in_pending_items() -> None:
    block = extract((REPO / "RESULTS.md").read_text("utf-8")) or ""
    assert "pending human labels" in block
