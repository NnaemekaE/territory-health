"""Hypothesis profiles. `make test` and CI use the "ci" profile: derandomized, so a property
test runs the same examples on every machine, and no per-example deadline, so a slow runner
does not fail a correct test. Set HYPOTHESIS_PROFILE=dev for random exploration."""

from __future__ import annotations

import os

from hypothesis import settings

settings.register_profile("ci", derandomize=True, deadline=None, print_blob=True)
settings.register_profile("dev", deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
