"""The new-opportunity card: what a seller sees when an opportunity starts from a typed name.

Two states side by side:
- empty: what a CRM gives today, the typed name and nothing else;
- resolved: the matched entity, its badge and one instruction, and, only for High and Medium
  badges, the inherited facts with their sources and dates.

`python -m territory.card "Caterpilar Inc" --country US` resolves any typed name offline with
the trained model and the committed policy (the same path as `territory.apply`), and prints
the card as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import pandas as pd

from territory.pipeline import slots_csv
from territory.scores.policy import HIGH, INSTRUCTIONS, MEDIUM, NOT_FOUND

SHOW_FACTS = (HIGH, MEDIUM)


def _f(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def card_from_account(acc: dict[str, Any], slots: pd.DataFrame, ents: dict[str, dict]) -> dict:
    typed = {
        k: (acc.get(k) if isinstance(acc.get(k), str) else "")
        for k in ("account_name", "website", "city", "country", "lei")
    }
    empty = {
        "title": typed["account_name"],
        "note": (
            "Today the record holds only what was typed: no company identifier, no linked "
            "facts, and no signal of how far to trust it."
        ),
    }
    b = acc["badge"]
    eid = acc.get("pred_entity_id") if isinstance(acc.get("pred_entity_id"), str) else None
    e = ents.get(eid) if eid else None
    resolved: dict[str, Any] = {
        "badge": b,
        "instruction": INSTRUCTIONS[b],
        "state": "resolved" if b in SHOW_FACTS else ("verify" if b != NOT_FOUND else "empty"),
        "ops": {
            "key_path": acc.get("key_path"),
            "link_probability": _f(acc.get("probability")),
            "coverage": _f(acc.get("coverage")),
            "freshness": _f(acc.get("freshness")),
            "confidence": _f(acc.get("confidence")),
            "candidate": e["name"] if e else None,
        },
        "why": acc.get("badge_reason") if isinstance(acc.get("badge_reason"), str) else "",
    }
    if b in SHOW_FACTS and e is not None:
        ids = {k.upper(): e[k] for k in ("cik", "lei", "qid") if e.get(k)}
        resolved.update(
            {
                "name": e["name"],
                "ids": ids,
                "location": ", ".join(x for x in (e.get("city"), e.get("country")) if x),
                "buying_entity": acc.get("buying_entity_name")
                if isinstance(acc.get("buying_entity_name"), str)
                else e["name"],
                "facts": [
                    {
                        "slot": s["slot"],
                        "status": s["status"],
                        "detail": s["detail"],
                        "source_url": s["source_url"] if isinstance(s["source_url"], str) else "",
                        "known_at": str(s["known_at"])[:10]
                        if isinstance(s["known_at"], str) and s["known_at"]
                        else "",
                        "fresh": s.get("fresh"),
                    }
                    for s in slots[slots["entity_id"] == eid].to_dict("records")
                ],
            }
        )
    return {"row_id": acc.get("row_id", ""), "typed": typed, "empty": empty, "resolved": resolved}


def resolve_one(
    name: str, website: str = "", country: str = "", city: str = "", lei: str = ""
) -> dict:
    """Resolve one typed name through the same path as a whole list (`territory.apply`)."""
    from territory.apply import load_fitted, score

    fitted = load_fitted()
    messy = pd.DataFrame(
        [
            {
                "row_id": "NEW",
                "account_name": name,
                "website": website,
                "city": city,
                "country": country,
                "lei": lei,
                "is_synthetic": False,
            }
        ]
    )
    accounts, slots = score(messy, None, fitted)
    if len(slots):
        slots = slots_csv(slots)
    ents = {r["entity_id"]: r for r in fitted.uni.to_dict("records")}
    return card_from_account(accounts.iloc[0].to_dict(), slots, ents)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Resolve a typed account name into a card.")
    ap.add_argument("name")
    ap.add_argument("--website", default="")
    ap.add_argument("--country", default="")
    ap.add_argument("--city", default="")
    ap.add_argument("--lei", default="")
    a = ap.parse_args(argv)
    card = resolve_one(a.name, a.website, a.country, a.city, a.lei)
    json.dump(card, sys.stdout, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
