"""Roll resolved rows up to distinct buying entities. A view, never a merge.

Every original row is kept. Each resolved row gets the buying entity it belongs to: the
GLEIF ultimate parent of the linked entity when GLEIF reports one, otherwise the linked
entity itself. Rows that share a buying entity are flagged with the reason. Rows below the
merge threshold are not rolled up; each counts as its own unresolved account.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from territory.frames import nonempty


@dataclass(frozen=True)
class RollupSummary:
    rows: int
    resolved_rows: int
    unresolved_rows: int
    resolved_buying_entities: int
    distinct_buying_entities: int  # resolved buying entities + unresolved rows
    rows_rolled_into_another: int


def buying_entity_of(entity_id: str | None, parent_of: dict[str, str | None]) -> str | None:
    if not nonempty(entity_id):
        return None
    seen = {entity_id}
    cur = entity_id
    while nonempty(parent_of.get(cur)):
        nxt = parent_of[cur]
        if nxt in seen:  # defensive: a reporting loop stops at the first repeat
            break
        seen.add(nxt)
        cur = nxt
    return cur


def rollup(accounts: pd.DataFrame, uni: pd.DataFrame) -> tuple[pd.DataFrame, RollupSummary]:
    """accounts: row_id, account_name, linked_entity_id (None when unresolved)."""
    parent_of = dict(zip(uni["entity_id"], uni["ultimate_parent_entity_id"], strict=True))
    name_of = dict(zip(uni["entity_id"], uni["name"], strict=True))
    out = accounts.copy()
    out["linked_entity_id"] = [nonempty(e) for e in out["linked_entity_id"]]
    out["buying_entity_id"] = pd.Series(
        [buying_entity_of(e, parent_of) for e in out["linked_entity_id"]],
        index=out.index,
        dtype=object,
    )
    sizes = out["buying_entity_id"].value_counts(dropna=True).to_dict()
    first_row = (
        out.dropna(subset=["buying_entity_id"])
        .sort_values("row_id")
        .groupby("buying_entity_id")["row_id"]
        .first()
        .to_dict()
    )
    reasons, flags = [], []
    for r in out.to_dict("records"):
        b, e = r["buying_entity_id"], r["linked_entity_id"]
        if not b:
            reasons.append("unresolved: counted as its own account")
            flags.append(False)
            continue
        parts = []
        if b != e:
            parts.append(f"subsidiary of {name_of.get(b, b)}")
        if sizes.get(b, 0) > 1 and first_row[b] != r["row_id"]:
            parts.append(f"same buying entity as {first_row[b]}")
        reasons.append("; ".join(parts) if parts else "self")
        flags.append(bool(parts))
    out["rollup_reason"] = reasons
    out["is_rolled_up"] = flags
    out["buying_group_size"] = [sizes.get(b, 1) if b else 1 for b in out["buying_entity_id"]]
    resolved = out["buying_entity_id"].notna()
    n_resolved_b = int(out.loc[resolved, "buying_entity_id"].nunique())
    n_unresolved = int((~resolved).sum())
    summary = RollupSummary(
        rows=len(out),
        resolved_rows=int(resolved.sum()),
        unresolved_rows=n_unresolved,
        resolved_buying_entities=n_resolved_b,
        distinct_buying_entities=n_resolved_b + n_unresolved,
        rows_rolled_into_another=int(resolved.sum()) - n_resolved_b,
    )
    return out, summary


def true_distinct_buying_entities(labels: pd.DataFrame) -> int:
    """The count the generator built in: true buying entities plus each no-match row."""
    b = labels["true_buying_entity_id"]
    return int(b[b != ""].nunique() + (b == "").sum())
