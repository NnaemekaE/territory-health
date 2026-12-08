"""Fabricated company names for the no-public-match class (SYNTHETIC).

Each name is built from a coined word (random syllables, seeded) plus an industry word and
sometimes a legal form. `make data` keeps only names whose coined word has zero hits in
GLEIF full-text search and appears in no candidate-universe name. That shows the names are
absent from the sources this project uses; it does not prove that no such company exists
anywhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_ONSETS = ("br", "c", "d", "f", "gl", "h", "k", "l", "m", "n", "pr", "qu", "r", "s", "t", "v", "z")
_VOWELS = ("a", "e", "i", "o", "u", "ae", "io")
_CODAS = ("", "l", "n", "r", "s", "x", "nd", "rt", "lm")
_ENDINGS = ("elle", "ova", "ix", "ara", "eon", "ency", "ium", "ora", "ane", "ette")
_INDUSTRY = (
    "Logistics",
    "Analytics",
    "Foods",
    "Industrial Supply",
    "Health Partners",
    "Freight",
    "Robotics",
    "Packaging",
    "Energy Services",
    "Materials",
    "Software",
    "Biosciences",
    "Retail Group",
    "Manufacturing",
)
_FORMS = ("", "", "Inc", "LLC", "Ltd", "GmbH", "SAS", "Corp")
_PLACES = (
    ("Columbus", "US"),
    ("Denver", "US"),
    ("Raleigh", "US"),
    ("Phoenix", "US"),
    ("Leeds", "GB"),
    ("Bristol", "GB"),
    ("Leipzig", "DE"),
    ("Bremen", "DE"),
    ("Lyon", "FR"),
    ("Nantes", "FR"),
)


def coined_word(rng: np.random.Generator) -> str:
    parts = [rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)]
    if rng.random() < 0.6:
        parts.append(rng.choice(_ONSETS) + rng.choice(_VOWELS))
    parts.append(rng.choice(_ENDINGS))
    return "".join(parts).capitalize()


def candidate_fabricated_names(seed: int, n: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng([seed, 8])
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    while len(out) < n:
        word = coined_word(rng)
        if word.lower() in seen or len(word) < 6:
            continue
        seen.add(word.lower())
        industry = str(rng.choice(_INDUSTRY))
        form = str(rng.choice(_FORMS))
        city, country = _PLACES[int(rng.integers(len(_PLACES)))]
        name = " ".join(x for x in (word, industry, form) if x)
        out.append({"name": name, "coined_token": word, "city": city, "country": country})
    return out
