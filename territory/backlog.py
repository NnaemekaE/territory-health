"""Collect next: missing and stale slots across the territory, ranked for the data team.

Ranking: account priority (user-supplied; higher first), then slot weight (identity before
financials before hierarchy before events; ASSUMPTION in territory/config.py), then row id.
Rows that resolve to the same entity share one backlog line per slot, carrying the highest
priority among them.

`top_gaps` groups the backlog by (gap, reason, action) across slots, because one action can
close several slots at once (a news feed fills both 8-K slots), and ranks the groups by the
total priority of the distinct accounts they touch. That is what the page shows as the top
five things to collect next.
"""

from __future__ import annotations

import json

import pandas as pd

from territory.config import SLOT_WEIGHT
from territory.scores.slots import NO_8K_IN_POOL, NO_8K_NOT_SEC, NOT_SEC_FILER, OUTSIDE_POOL

ACTION = {
    "no confident match": "Resolve the account: confirm the legal name, website, or LEI",
    NOT_SEC_FILER: (
        "Source financials from a national registry (for example annual accounts), licensed "
        "data, or the customer"
    ),
    OUTSIDE_POOL: "Fetch SEC submissions and companyfacts for this CIK",
    NO_8K_NOT_SEC: "Add a news or press-release feed for leadership and event signals",
    NO_8K_IN_POOL: "Read 6-K reports, or add a news or press-release feed",
    "no LEI, so no GLEIF hierarchy": "Find the LEI, or map the parent from filings",
    "GLEIF reports a parent; relationship not fetched": "Fetch the GLEIF parent relationship",
    "LEI record carries no Level 2 data": "Map the parent from filings or a registry",
    "stale": "Refresh this slot from its source",
}


def backlog(accounts: pd.DataFrame, slots: pd.DataFrame) -> pd.DataFrame:
    """accounts: row_id, account_name, account_priority, linked_entity_id, badge.
    slots: entity_id, slot, status, detail, fresh, stale_reason."""
    rows = []
    by_entity = {k: g for k, g in slots.groupby("entity_id")}
    keyed = accounts.assign(
        account_key=accounts["linked_entity_id"].where(
            accounts["linked_entity_id"].notna(), "row:" + accounts["row_id"]
        )
    )
    for key, grp in keyed.groupby("account_key", sort=True):
        prio = int(grp["account_priority"].max())
        rids = ",".join(sorted(grp["row_id"]))
        names = "; ".join(sorted(set(grp["account_name"])))
        if key.startswith("row:"):
            rows.append(_gap(rids, names, None, prio, "identity", "missing", "no confident match"))
            continue
        for s in by_entity.get(key, pd.DataFrame()).to_dict("records"):
            if s["status"] == "missing":
                rows.append(_gap(rids, names, key, prio, s["slot"], "missing", s["detail"]))
            elif s.get("fresh") is False:
                why = s.get("stale_reason") or s.get("freshness_rule") or ""
                rows.append(_gap(rids, names, key, prio, s["slot"], "stale", f"stale: {why}"))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["slot_weight"] = out["slot"].map(SLOT_WEIGHT)
    out = out.sort_values(
        ["account_priority", "slot_weight", "row_ids"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def _gap(rids, names, entity_id, prio, slot, kind, reason) -> dict:
    action = ACTION.get(reason, ACTION["stale"] if kind == "stale" else "Investigate")
    return {
        "row_ids": rids,
        "account_names": names,
        "entity_id": entity_id or "",
        "account_priority": prio,
        "slot": slot,
        "gap": kind,
        "reason": reason,
        "suggested_action": action,
        "is_synthetic": True,
    }


def top_gaps(bl: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """One row per (gap, reason, action): the slots it closes, the distinct accounts (linked
    entities, or unresolved rows) and rows it touches, and their total priority, each account
    counted once."""
    if bl.empty:
        return bl
    order = {s: i for i, s in enumerate(SLOT_WEIGHT)}
    b = bl.assign(account=bl["entity_id"].where(bl["entity_id"] != "", "row:" + bl["row_ids"]))
    rows = []
    for (gap, reason, action), g in b.groupby(["gap", "reason", "suggested_action"], sort=True):
        accounts = g.drop_duplicates("account")
        row_ids = {r for ids in accounts["row_ids"] for r in str(ids).split(",")}
        rows.append(
            {
                "slots": ", ".join(sorted(set(g["slot"]), key=order.get)),
                "gap": gap,
                "reason": reason,
                "suggested_action": action,
                "accounts": len(accounts),
                "rows": len(row_ids),
                "priority_total": int(accounts["account_priority"].sum()),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["priority_total", "accounts", "slots"], ascending=[False, False, True], kind="stable"
        )
        .head(k)
        .reset_index(drop=True)
    )


def missing_list(s: str) -> list[str]:
    return json.loads(s) if isinstance(s, str) and s else []
