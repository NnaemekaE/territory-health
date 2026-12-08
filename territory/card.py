"""The new-opportunity card: what a seller sees when an opportunity starts from a typed name.

Two states side by side:
- empty: what a CRM gives today, the typed name and nothing else;
- resolved: the matched entity, its badge and one instruction, and, only for High and Medium
  badges, the inherited facts with their sources and dates.

`python -m territory.card "Caterpilar Inc" --country US` resolves any typed name offline with
the trained model and the committed policy, and prints the card as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import pandas as pd

from territory.config import AS_OF, DERIVED
from territory.pipeline import MODEL_FILE, POLICY_FILE
from territory.resolve.keys import hard_key_links
from territory.resolve.prepare import messy_features, universe_records
from territory.resolve.splink_model import BLOCKING_RULE_NAMES, load_model, predict
from territory.scores.confidence import confidence
from territory.scores.coverage import coverage
from territory.scores.freshness import add_freshness, freshness
from territory.scores.policy import HIGH, INSTRUCTIONS, MEDIUM, NOT_FOUND, Policy, badge
from territory.scores.slots import load_public_facts, slot_table
from territory.universe.unify import load_universe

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
        for k in ("account_name", "website", "city", "country")
    }
    empty = {
        "title": typed["account_name"],
        "note": "Record starts empty: no identifiers, no facts, no badge.",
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
    uni = load_universe()
    pol_doc = json.loads((DERIVED / POLICY_FILE).read_text("utf-8"))
    model = load_model(DERIVED / MODEL_FILE)
    messy = pd.DataFrame(
        [
            {
                "row_id": "NEW",
                "account_name": name,
                "website": website,
                "city": city,
                "country": country,
                "lei": lei,
            }
        ]
    )
    left = messy_features(messy)
    hk = hard_key_links(left, uni)
    tau = pol_doc["threshold"]["threshold"]
    if len(hk):
        path = hk["key_path"].iloc[0]
        eid, prob = hk["entity_id"].iloc[0], pol_doc["key_paths"][path]["probability"]
    else:
        right = universe_records(uni)
        pred = predict(left, right, model)
        if len(pred):
            ent_of = dict(zip(right["unique_id"], right["entity_id"], strict=True))
            top = pred.iloc[0]
            eid, prob = ent_of[top["unique_id_r"]], float(top["match_probability"])
            path = f"splink: {BLOCKING_RULE_NAMES[int(top['match_key'])]}"
        else:
            eid, prob, path = None, None, "none: no candidate in any block"
    ents = {r["entity_id"]: r for r in uni.to_dict("records")}
    accepted = eid is not None and prob is not None and prob >= tau
    conf, _ = confidence(prob, ents.get(eid) if eid else None, via_parent=False)
    pol = Policy(**pol_doc["policy"])
    b = badge(conf, accepted, prob, pol)
    slots = pd.DataFrame()
    cov = fr = None
    if accepted:
        pf = load_public_facts(uni, AS_OF)
        slots = add_freshness(slot_table([eid], pf), uni, AS_OF)
        cov = float(coverage(slots).get(eid, 0.0))
        f = freshness(slots).get(eid)
        fr = None if f is None or pd.isna(f) else float(f)
        for col in ("known_at",):
            slots[col] = slots[col].map(lambda v: "" if v is None or pd.isna(v) else str(v))
    acc = {
        "row_id": "NEW",
        **messy.iloc[0].to_dict(),
        "badge": b,
        "pred_entity_id": eid,
        "probability": prob,
        "key_path": path,
        "coverage": cov,
        "freshness": fr,
        "confidence": conf,
    }
    return card_from_account(acc, slots, ents)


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
