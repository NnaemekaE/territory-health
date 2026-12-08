"""As-of safety of the slot model, checked with asofkit canaries.

Future-dated canary rows (known after the as-of instant) are planted next to the real SEC
events, facts, and filings. Scoring at the as-of instant must not surface any of them.
Scoring after their known_at must surface them, so a slot model that shows nothing cannot
pass.
"""

from __future__ import annotations

import shutil

import pandas as pd
import pytest

from asofkit.canary import find_canary_leaks, make_canaries
from territory.config import AS_OF, DERIVED, PUBLIC
from territory.pipeline import SLOTS_FILE
from territory.scores.slots import load_public_facts, slot_table
from territory.universe.build import FILES
from territory.universe.unify import load_universe

LEAD = pd.Timedelta(days=3)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("public")
    uni = load_universe()
    slots = pd.read_csv(DERIVED / SLOTS_FILE, dtype=str, keep_default_na=False)
    sec_entities = sorted(set(slots.loc[slots["source"] == "sec", "entity_id"]))[:12]
    assert sec_entities, "no SEC-backed entity in the committed slots"
    canaries, facts_c, events_c = make_canaries(sec_entities, [AS_OF], lead=LEAD, seed=11)

    facts = pd.read_parquet(PUBLIC / FILES["sec_facts"])
    events = pd.read_parquet(PUBLIC / FILES["sec_events"])
    filings = pd.read_parquet(PUBLIC / FILES["sec_filings"])
    pd.concat([facts, facts_c.reindex(columns=facts.columns)], ignore_index=True).to_parquet(
        tmp / FILES["sec_facts"]
    )
    pd.concat([events, events_c.reindex(columns=events.columns)], ignore_index=True).to_parquet(
        tmp / FILES["sec_events"]
    )
    # One future-dated annual filing per entity, carrying the canary token in its URL.
    fut = []
    for c in canaries:
        if c.table != "facts":
            continue
        row = filings.iloc[0].to_dict()  # a real row as a template keeps every dtype
        row.update(
            entity_id=c.entity_id,
            cik=c.entity_id.removeprefix("cik:"),
            form="10-K",
            items="",
            accepted_at=c.known_at,
            known_at=c.known_at,
            filing_date=c.known_at.date(),
            report_date=(AS_OF - pd.Timedelta(days=30)).date(),
            accession=c.token,
            source_url=f"canary://{c.token}",
        )
        fut.append(row)
    pd.concat([filings, pd.DataFrame(fut, columns=filings.columns)], ignore_index=True).to_parquet(
        tmp / FILES["sec_filings"]
    )
    for name in FILES.values():
        if not (tmp / name).exists():
            shutil.copy(PUBLIC / name, tmp / name)
    return tmp, uni, sec_entities, canaries


def test_no_canary_visible_at_the_as_of_instant(planted) -> None:
    tmp, uni, ents, canaries = planted
    table = slot_table(ents, load_public_facts(uni, AS_OF, public=tmp))
    assert find_canary_leaks(table.to_dict("records"), canaries) == []


def test_canaries_surface_after_known_at(planted) -> None:
    tmp, uni, ents, canaries = planted
    later = AS_OF + 2 * LEAD
    table = slot_table(ents, load_public_facts(uni, later, public=tmp))
    found = {leak.token for leak in find_canary_leaks(table.to_dict("records"), canaries)}
    assert found, "planted canaries never surfaced: the check could not detect a leak"


def test_committed_slots_respect_the_as_of_instant() -> None:
    slots = pd.read_csv(DERIVED / SLOTS_FILE, dtype=str, keep_default_na=False)
    known = pd.to_datetime(slots.loc[slots["known_at"] != "", "known_at"], utc=True)
    assert (known <= AS_OF).all()
