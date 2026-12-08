"""Coverage: the share of the five slots that some source covers (filled or known none)."""

from __future__ import annotations

import pandas as pd

from territory.config import SLOTS
from territory.scores.slots import FILLED, KNOWN_NONE


def coverage(slots: pd.DataFrame) -> pd.Series:
    """slots: entity_id, slot, status. Returns coverage in [0, 1] per entity_id."""
    covered = slots["status"].isin([FILLED, KNOWN_NONE])
    return covered.groupby(slots["entity_id"]).sum() / len(SLOTS)


def missing_slots(slots: pd.DataFrame) -> pd.Series:
    miss = slots[~slots["status"].isin([FILLED, KNOWN_NONE])]
    out = miss.groupby("entity_id")["slot"].apply(list)
    return out.reindex(slots["entity_id"].unique()).map(lambda x: x if isinstance(x, list) else [])
