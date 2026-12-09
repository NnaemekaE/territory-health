"""Score your own territory list with the committed model and policy (offline).

    make territory LIST=data/local/my_accounts.csv [PRIORITY=data/local/priority.csv] [OUT=...]

Input: a CSV with an account_name column and, when you have them, website, city, country, and
lei columns. A row_id column is kept if present; otherwise rows are numbered U0001 onward.
Optional priority CSV: row_id, account_priority (an integer; higher is more important); every
account counts the same without it.

Output (default data/local/out, which git ignores): accounts.csv (one row per input row, with
badge, instruction, and the three scores), collect_next_backlog.csv, and
thin_coverage_accounts.jsonl in the export schema. Nothing is fitted here and no network
request is made: the list goes through `territory.pipeline.score_list`, the same path the
evaluation list takes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from territory.backlog import backlog
from territory.config import AS_OF, DERIVED, REPO
from territory.exports import thin_coverage_rows
from territory.pipeline import LIST_COLUMNS, MODEL_FILE, POLICY_FILE, score_list
from territory.resolve.prepare import universe_records
from territory.resolve.splink_model import load_model
from territory.scores.policy import Policy
from territory.scores.slots import PublicFacts, load_public_facts
from territory.universe.unify import load_universe

DEFAULT_OUT = REPO / "data" / "local" / "out"
INPUT_COLUMNS = ("account_name", "website", "city", "country", "lei")


@dataclass
class Fitted:
    """Everything a scored list needs, read from data/derived and data/public."""

    uni: pd.DataFrame
    right: pd.DataFrame
    model: dict[str, Any]
    key_paths: dict[str, Any]
    threshold: float
    policy: Policy
    facts: PublicFacts


def load_fitted() -> Fitted:
    uni = load_universe()
    doc = json.loads((DERIVED / POLICY_FILE).read_text("utf-8"))
    return Fitted(
        uni=uni,
        right=universe_records(uni),
        model=load_model(DERIVED / MODEL_FILE),
        key_paths=doc["key_paths"],
        threshold=float(doc["threshold"]["threshold"]),
        policy=Policy(**doc["policy"]),
        facts=load_public_facts(uni, AS_OF),
    )


def read_list(path: Path, is_synthetic: bool = False) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "account_name" not in raw:
        raise SystemExit(f"{path}: needs an account_name column")
    out = pd.DataFrame({c: raw.get(c, "") for c in INPUT_COLUMNS})
    if "row_id" in raw:
        out.insert(0, "row_id", raw["row_id"].astype(str))
    else:
        out.insert(0, "row_id", [f"U{i:04d}" for i in range(1, len(raw) + 1)])
    if not out["row_id"].is_unique:
        raise SystemExit(f"{path}: row_id values must be unique")
    out = out[out["account_name"].str.strip() != ""].reset_index(drop=True)
    return out.assign(is_synthetic=is_synthetic)


def read_priority(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    df = pd.read_csv(path, dtype={"row_id": str})
    return df[["row_id", "account_priority"]]


def score(
    messy: pd.DataFrame, priority: pd.DataFrame | None = None, fitted: Fitted | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = fitted or load_fitted()
    accounts, slots, _ = score_list(
        messy,
        priority,
        f.uni,
        f.right,
        f.model,
        f.key_paths,
        f.threshold,
        f.policy,
        f.facts,
    )
    return accounts, slots


def apply(list_path: Path, priority_path: Path | None = None, out: Path = DEFAULT_OUT) -> Path:
    fitted = load_fitted()
    accounts, slots = score(read_list(list_path), read_priority(priority_path), fitted)
    out.mkdir(parents=True, exist_ok=True)
    accounts[LIST_COLUMNS].to_csv(out / "accounts.csv", index=False)
    bl = backlog(accounts, slots)
    if len(bl):
        bl = bl.assign(is_synthetic=False)
    bl.to_csv(out / "collect_next_backlog.csv", index=False)
    with open(out / "thin_coverage_accounts.jsonl", "w", encoding="utf-8") as fh:
        for r in thin_coverage_rows(accounts, fitted.uni):
            fh.write(json.dumps(r) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a territory list with the committed model.")
    ap.add_argument("list", type=Path)
    ap.add_argument("--priority", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    out = apply(a.list, a.priority, a.out)
    print(f"wrote {out / 'accounts.csv'}, the backlog, and the thin-coverage export")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
