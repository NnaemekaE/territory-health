"""Render site/index.html: a single static page that opens from disk (no server, no network).

Every number on the page comes from the same committed outputs that `make results` reads.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jinja2
import pandas as pd

from territory.backlog import top_gaps
from territory.card import card_from_account
from territory.config import AS_OF, DERIVED, EVALUATION_SEED, EXPORTS, SEED, SITE
from territory.evaluate.evaluate import Evaluation
from territory.exports import BACKLOG_FILE
from territory.messy.generate import EVAL_MESSY_FILE, MESSY_FILE
from territory.pipeline import ACCOUNTS_FILE, SLOTS_FILE
from territory.text import clean
from territory.universe.unify import load_universe

TEMPLATES = Path(__file__).parent / "templates"
TABLE_ROWS = 100


def pct(x: Any, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * float(x):.{nd}f}%"


def num(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{float(x):.{nd}f}"


def _scrub(obj: Any) -> Any:
    """Recursively clean strings (no long dashes) and turn NaN into None for JSON."""
    if isinstance(obj, str):
        return clean(obj)
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_scrub(v) for v in obj]
    return obj


def calibration_points(ev: Evaluation) -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []
    cal = ev.evaluation.calibration
    if cal.empty:
        return pts
    for r in cal.to_dict("records"):
        if not r.get("n"):
            continue
        pts.append(
            {
                "bin": r["bin"],
                "n": int(r["n"]),
                "x": float(r["mean_probability"]),
                "y": float(r["observed_correct"]),
                "lo": float(r["observed_ci_low"]),
                "hi": float(r["observed_ci_high"]),
            }
        )
    return pts


def _text(v: Any) -> str:
    return v if isinstance(v, str) else ""


def short_path(path: Any) -> str:
    """The key path in plain words: 'hard:lei' -> 'typed LEI'; 'splink: x' -> 'name: x'."""
    p = _text(path)
    hard = {"hard:lei": "typed LEI", "hard:domain": "typed website", "hard:ticker": "typed ticker"}
    if p in hard:
        return hard[p]
    if p.startswith("splink: "):
        return "name: " + p[len("splink: ") :]
    return p.replace("none: ", "")


def default_card(cards: list[dict]) -> int:
    """The case the card is for: a High row the matcher (not a typed key) resolved, with the
    best coverage, so the empty and resolved records differ the most. First by row id on ties."""
    best, best_cov = 0, -1.0
    for i, c in enumerate(cards):
        r = c["resolved"]
        if r["badge"] == "High" and str(r["ops"]["key_path"]).startswith("splink"):
            cov = r["ops"]["coverage"] or 0.0
            if cov > best_cov:
                best, best_cov = i, cov
    return best


def render(ev: Evaluation, sha: str, generated: str) -> str:
    acc = pd.read_csv(DERIVED / ACCOUNTS_FILE, dtype={"row_id": str})
    slots = pd.read_csv(DERIVED / SLOTS_FILE, dtype=str, keep_default_na=False)
    slots["fresh"] = slots["fresh"].map({"True": True, "False": False}).astype(object)
    backlog = pd.read_csv(EXPORTS / BACKLOG_FILE, dtype=str)
    backlog["account_priority"] = backlog["account_priority"].astype(int)
    uni = load_universe()
    ents = {r["entity_id"]: r for r in uni.to_dict("records")}

    table = acc.sort_values(["account_priority", "row_id"], ascending=[False, True]).head(
        TABLE_ROWS
    )
    rows = []
    for a in table.to_dict("records"):
        miss = json.loads(a["missing_slots"])
        rows.append(
            {
                "row_id": a["row_id"],
                "typed": a["account_name"],
                "typed_site": _text(a["website"]),
                "typed_lei": _text(a["lei"]),
                "priority": int(a["account_priority"]),
                "matched": a["pred_name"] if a["badge"] in ("High", "Medium") else "",
                "candidate": a["pred_name"] if isinstance(a["pred_name"], str) else "",
                "badge": a["badge"],
                "instruction": a["instruction"],
                "key_path": short_path(a["key_path"]),
                "probability": num(a["probability"], 3),
                "coverage": pct(a["coverage"]),
                "freshness": pct(a["freshness"]),
                "confidence": num(a["confidence"], 3),
                "buying": a["buying_entity_name"]
                if isinstance(a["buying_entity_name"], str)
                else "",
                "rolled_into": _text(a["rollup_reason"])
                if str(a["is_rolled_up"]) == "True"
                else "",
                "why": _text(a["badge_reason"]),
                "missing": ", ".join(miss) if miss else "none",
            }
        )

    cards = [
        card_from_account(a, slots, ents) for a in acc.sort_values("row_id").to_dict("records")
    ]
    gaps = top_gaps(backlog, 5).to_dict("records")
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(TEMPLATES),
        autoescape=jinja2.select_autoescape(["html", "j2"]),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    env.filters["pct"] = pct
    env.filters["num"] = num
    tpl = env.get_template("index.html.j2")
    e = ev.evaluation
    html = tpl.render(
        sha=sha,
        generated=generated,
        seed=SEED,
        evaluation_seed=EVALUATION_SEED,
        messy_file=MESSY_FILE,
        eval_file=EVAL_MESSY_FILE,
        as_of=AS_OF.strftime("%Y-%m-%d %H:%M UTC"),
        ev=ev,
        terr=ev.territory,
        e=e,
        nc=ev.no_city,
        by_class=_scrub(e.by_class.to_dict("records")),
        overall=_scrub(e.overall),
        policy_rows=_scrub(e.policy_table.to_dict("records")),
        sensitivity=_scrub(ev.sensitivity.to_dict("records")),
        chosen_row=_scrub(
            ev.sensitivity[ev.sensitivity["ratio"] == ev.threshold["ratio"]].to_dict("records")[0]
        ),
        rows=_scrub(rows),
        n_rows=len(acc),
        table_rows=len(rows),
        gaps=_scrub(gaps),
        cards=_scrub(cards),
        default_card=default_card(cards),
        cal_points=calibration_points(ev),
    )
    return clean_lines(html)


def clean_lines(html: str) -> str:
    for d in ("\u2014", "\u2013"):
        html = html.replace(d, "-")
    return "\n".join(line.rstrip() for line in html.splitlines()) + "\n"


def write_site(ev: Evaluation, sha: str, generated: str) -> Path:
    SITE.mkdir(parents=True, exist_ok=True)
    out = SITE / "index.html"
    out.write_text(render(ev, sha, generated), "utf-8")
    return out
