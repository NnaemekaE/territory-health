"""vendor/asofkit is an unmodified copy of the asofkit-v0.1.0 tag."""

from __future__ import annotations

import hashlib
import re

from repo_files import REPO

VENDOR = REPO / "vendor" / "asofkit"


def test_vendored_files_match_recorded_hashes() -> None:
    doc = (VENDOR / "VENDORED.md").read_text("utf-8")
    assert "asofkit-v0.1.0" in doc
    assert "ca9af030d4763afa618c1db8c850ea2cb0f08f73" in doc
    recorded = dict(
        (path, digest) for digest, path in re.findall(r"^([0-9a-f]{64})  \./(\S+)$", doc, re.M)
    )
    assert len(recorded) == 30
    actual = {
        p.relative_to(VENDOR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in VENDOR.rglob("*")
        if p.is_file() and p.name != "VENDORED.md" and "__pycache__" not in p.parts
    }
    assert actual == recorded
