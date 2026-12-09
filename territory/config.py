"""Paths and documented defaults. Every number here is an ASSUMPTION unless stated otherwise."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
PUBLIC = DATA / "public"
SYNTH = DATA / "SYNTHETIC"
DERIVED = DATA / "derived"
EXPORTS = REPO / "exports"
SITE = REPO / "site"
CACHE = REPO / "cache"

APP_NAME = "territory-health"

# One seed for every random step (sampling, perturbation, splits, bootstrap).
SEED = 20261208

# The territory snapshot is scored as of this instant. Only rows with known_at <= AS_OF are
# used. The public data was retrieved later on the same day, so nothing after AS_OF can leak.
AS_OF = pd.Timestamp("2026-12-08T00:00:00Z")

# SEC pool: companies drawn from Wikidata items that carry a CIK and a NYSE or NASDAQ listing.
SEC_POOL_SIZE = 400
# Filing history needed to find the newest annual report and 12 months of 8-K events.
SEC_HISTORY_SINCE = dt.date(2024, 1, 1)
SEC_EVENTS_FROM = dt.date(2025, 6, 1)
SEC_EVENTS_TO = dt.date(2026, 12, 7)
SEC_PERIOD_FROM = dt.date(2023, 1, 1)
SEC_PERIOD_TO = dt.date(2026, 12, 31)

# GLEIF slice: four jurisdictions of the legal address.
GLEIF_COUNTRIES = ("US", "GB", "DE", "FR")
GLEIF_US_ANCHORS = 60  # SEC pool companies with an LEI whose subsidiaries are fetched
GLEIF_NONUS_ANCHORS_PER_COUNTRY = 15  # listed groups per non-US country
GLEIF_CHILD_PAGES = 2  # pages of 200 children per anchor
GLEIF_SAMPLE_PAGES_PER_COUNTRY = 2  # seeded random pages of 200 general records per country
GLEIF_RATE_PER_SECOND = 0.8  # 48 per minute; GLEIF's stated limit is 60 per minute per user
WIKIDATA_RATE_PER_SECOND = 0.5

# Messy list: 8 classes of 25 rows.
ROWS_PER_CLASS = 25
DIFFICULTY_CLASSES = (
    "exact_legal_name",
    "ticker_or_abbreviation",
    "typo",
    "subsidiary",
    "private_with_lei",
    "non_us",
    "duplicate_or_parent_child",
    "no_public_match",
)
TRAIN_SHARE = 0.5  # half the rows fit the model and choose cutoffs; half are development rows
# The evaluation list: a second list from the same generator with a new seed, sharing no
# company with the main list. It is drawn after every design decision and used for none.
EVALUATION_SEED = 20261209
EVALUATION_ROWS_PER_CLASS = 15  # the 15 fabricated no-match names the main list left unused

# Fellegi-Sunter m and u probabilities: pseudo-count added to every comparison level before
# dividing, so a level no labelled pair fell into (for example a country mismatch among true
# matches) gets a small probability instead of zero.
M_SMOOTHING = 1.0
# Folds for out-of-fold scores on the training split; the threshold and the badge cutoffs are
# chosen on those scores, never on in-sample ones.
OOF_FOLDS = 5

# Threshold ADR: a false merge costs this many times a missed match.
COST_FALSE_MERGE = 5.0
COST_MISSED_MATCH = 1.0
COST_RATIOS_FOR_SENSITIVITY = (1.0, 2.0, 5.0, 10.0, 20.0)

# Confidence policy targets (observed precision a badge must reach).
TARGET_PRECISION_HIGH = 0.95
TARGET_PRECISION_MEDIUM = 0.80

# Source tiers along the evidence path. Confidence = min(link probability, tiers on path).
SOURCE_TIER = {
    "sec": 0.99,  # registrant's own regulatory filing index
    "gleif_fully_corroborated": 0.98,
    "gleif_other": 0.90,  # entity-supplied or partially corroborated LEI record
    "wikidata": 0.85,  # community-maintained identifiers
}

# Freshness expectations by slot. SEC deadlines are sourced facts from the SEC form
# instructions (docs/VERIFICATION.md); the refresh windows are ASSUMPTIONS.
TENK_DEADLINE_DAYS = {"large_accelerated": 60, "accelerated": 75, "other": 90}
TWENTYF_DEADLINE_DAYS = 120  # Form 20-F: within four months of fiscal year end
EVENT_SNAPSHOT_MAX_AGE_DAYS = 7  # 8-K items are due within 4 business days
IDENTITY_SNAPSHOT_MAX_AGE_DAYS = 30
LEADERSHIP_WINDOW_DAYS = 365
EVENT_WINDOW_DAYS = 90

SLOTS = ("identity", "annual_financials", "leadership_12m", "event_90d", "hierarchy")

# Collect-next ranking (ASSUMPTION): within one account priority, gaps in heavier slots come
# first.
SLOT_WEIGHT = {
    "identity": 5,
    "annual_financials": 4,
    "hierarchy": 3,
    "leadership_12m": 2,
    "event_90d": 1,
}
# Thin-coverage export (ASSUMPTION): an account is thin at or below this coverage, or when its
# badge withholds facts.
THIN_COVERAGE = 0.6
# The new-opportunity card and the badge floor: a best candidate below this probability means
# the record starts empty (ASSUMPTION).
NOT_FOUND_FLOOR = 0.5
# An account priority for lists that carry none (ASSUMPTION): every account counts the same.
DEFAULT_PRIORITY = 1
