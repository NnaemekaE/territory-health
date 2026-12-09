"""`make results`: run the offline pipeline, then write RESULTS.md, the README results block,
the exports, and site/index.html.

Every number in the README comes from here. The block between the results markers in
README.md must be byte-identical to the one in RESULTS.md; a test enforces it, and another
test recomputes the block from the committed outputs.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import re
import subprocess
from importlib.metadata import version
from typing import Any

import pandas as pd

from territory.backlog import backlog, top_gaps
from territory.config import (
    AS_OF,
    COST_FALSE_MERGE,
    DERIVED,
    EVALUATION_SEED,
    EXPORTS,
    PUBLIC,
    REPO,
    SEED,
    SLOTS,
    SYNTH,
)
from territory.evaluate.evaluate import Evaluation, evaluate
from territory.evaluate.metrics import wilson
from territory.exports import AUDIT_FILE, BACKLOG_FILE, THIN_FILE, write_exports
from territory.pipeline import ACCOUNTS_FILE, SLOTS_FILE, run
from territory.universe.unify import load_universe

START, END = "<!-- results:start -->", "<!-- results:end -->"
COMMAND = "make results  (uv run python -m territory.results)"


# Files `make results` itself rewrites. Their state says nothing about the code the numbers
# were computed from, so they do not mark the SHA dirty.
GENERATED = ("RESULTS.md", "README.md", "site", "exports", "data/derived")


def git_sha() -> str:
    """HEAD, with "-dirty" when tracked code or data differ from it."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        exclude = [f":(exclude){p}" for p in GENERATED]
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", *exclude],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def pct(x, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * float(x):.{nd}f}%"


def f3(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{float(x):.3f}"


def count(n: int, one: str, many: str | None = None) -> str:
    """'1 false merge', '2 false merges'."""
    return f"{n} {one if n == 1 else (many or one + 's')}"


def ci(lo, hi) -> str:
    if lo is None or (isinstance(lo, float) and math.isnan(lo)):
        return "n/a"
    return f"{pct(lo)} to {pct(hi)}"


def universe_lines() -> list[str]:
    uni = load_universe()
    manifest = json.loads((PUBLIC / "MANIFEST.json").read_text("utf-8"))
    src = uni["sources"].map(json.loads)
    wd = pd.read_parquet(PUBLIC / "wikidata_items.parquet")
    cik_items = wd[wd["origin"] == "cik_query"]
    n_cik_items = cik_items["qid"].nunique()
    with_lei = cik_items[cik_items["leis"] != "[]"]["qid"].nunique()
    with_site = cik_items[cik_items["websites"] != "[]"]["qid"].nunique()
    pool = uni[uni["in_sec_pool"]]
    pool_with_q = int(pool["qid"].notna().sum())
    pool_with_lei = int(pool["lei"].notna().sum())
    pool_with_site = int((pool["website_domains"] != "[]").sum())
    roles = uni["gleif_role"].value_counts().to_dict()
    ciks = cik_items["cik"].fillna("")
    bad_cik = int(((ciks != "") & ~ciks.str.fullmatch(r"\d{10}")).sum())
    multi_cik = int((cik_items[ciks != ""].groupby("qid")["cik"].nunique() > 1).sum())
    sec = pd.read_parquet(PUBLIC / "sec_companies.parquet")
    sec_lei = int((sec["sec_lei"].fillna("") != "").sum())
    sec_site = int((sec["website"].fillna("") != "").sum())
    rels = pd.read_parquet(PUBLIC / "gleif_relationships.parquet")
    from_valid = int((rels["known_at"] == rels["valid_from"]).sum())
    after_as_of = int((rels["known_at"] > AS_OF).sum())
    return [
        "### Candidate universe (MEASURED, real public records)",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Entities in the universe | {len(uni)} |",
        f"| ... with an SEC CIK | {int(uni['cik'].notna().sum())} |",
        f"| ... with an LEI | {int(uni['lei'].notna().sum())} |",
        f"| ... with a Wikidata QID | {int(uni['qid'].notna().sum())} |",
        f"| SEC pool (submissions and XBRL fetched) | {len(pool)} companies |",
        f"| SEC ticker file | {manifest['sec']['ticker_file_outcome'].split(':')[0]} |",
        f"| Entities only known from GLEIF | {int(src.map(lambda s: s == ['gleif']).sum())} |",
        f"| GLEIF slice: subsidiaries of anchor groups, sampled entities | "
        f"{roles.get('subsidiary', 0)}, "
        f"{sum(v for k, v in roles.items() if str(k).startswith('sample_'))} |",
        f"| Wikidata items with a CIK (P5531): with an LEI (P1278), with a website (P856) | "
        f"{n_cik_items}: {with_lei} ({pct(with_lei / n_cik_items)}), "
        f"{with_site} ({pct(with_site / n_cik_items)}) |",
        f"| SEC pool companies with a QID, an LEI, a website domain | "
        f"{pool_with_q}, {pool_with_lei}, {pool_with_site} of {len(pool)} |",
        f"| SEC submissions that carry an LEI, a website | {sec_lei}, {sec_site} of {len(sec)} |",
        f"| Wikidata P5531 values that are not 10-digit CIKs (ignored) | {bad_cik} |",
        f"| Wikidata items carrying more than one CIK (one entity per CIK) | {multi_cik} |",
        f"| GLEIF relationships: known_at set by validFrom (not lastUpdateDate) | "
        f"{from_valid} of {len(rels)} |",
        f"| GLEIF relationships known only after the as-of instant | {after_as_of} |",
        "",
    ]


def verdict_words(row: dict) -> str:
    v = row.get("verdict")
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "no accounts"
    if v == "not confirmed":
        return f"not confirmed (needs {int(row['n_to_confirm'])} all-correct accounts)"
    return str(v)


def prf_lines(rows: list[dict]) -> list[str]:
    out = [
        "| Class | n | Links accepted | Correct | False merges | Precision (CI) | Recall (CI) | F1 (CI) |",  # noqa: E501
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in rows:
        out.append(
            f"| {c['class']} | {c['n']} | {c['links_shown']} | {c['correct']} | "
            f"{c['false_merges']} | {pct(c['precision'])} ({ci(c['precision_lo'], c['precision_hi'])}) | "  # noqa: E501
            f"{pct(c['recall'])} ({ci(c['recall_lo'], c['recall_hi'])}) | "
            f"{f3(c['f1'])} ({f3(c['f1_lo'])} to {f3(c['f1_hi'])}) |"
        )
    return out


def policy_lines(table: pd.DataFrame) -> list[str]:
    out = [
        "| Badge | Accounts | Facts shown | Link precision (CI) | Target reached? | True match existed |",  # noqa: E501
        "|---|---|---|---|---|---|",
    ]
    for row in table.to_dict("records"):
        if row["facts_shown"]:
            prec = f"{pct(row['precision'])} ({ci(row['ci_low'], row['ci_high'])})"
            meets = verdict_words(row)
        else:
            prec, meets = "not applicable", "abstains"
        out.append(
            f"| {row['badge']} | {row['n']} | {'yes' if row['facts_shown'] else 'no'} | {prec} | "
            f"{meets} | {row['true_match_existed']} |"
        )
    return out


def key_path_notes(kp: dict[str, Any], high: float) -> list[str]:
    """Which typed keys can reach High, and which one would lose it to a single wrong link."""
    word = {"lei": "LEI", "domain": "website", "ticker": "ticker"}
    capped = [word.get(k.split(":")[1], k) for k, v in kp.items() if v["probability"] < high]
    edge = [
        word.get(k.split(":")[1], k)
        for k, v in kp.items()
        if v["probability"] >= high and (v["correct"] + 1) / (v["n"] + 3) < high
    ]
    out = []
    if capped:
        out.append(
            f"A typed {' or '.join(capped)} gives Medium at best: its probability is below the "
            f"High cutoff {f3(high)} because the training split holds few such rows, not "
            "because the key is weak."
        )
    if edge:
        out.append(
            f"A typed {' or '.join(edge)} reaches High by a thin margin: one wrong link of that "
            "kind in training would move every such account to Medium."
        )
    return [" ".join(out)] if out else []


def band_lines(ev: Evaluation) -> list[str]:
    """Why the evidence test held (or moved) the threshold at the stated cost ratio."""
    s = ev.sensitivity[ev.sensitivity["ratio"] == COST_FALSE_MERGE].iloc[0]
    n, k = int(s["previous_band_n"]), int(s["previous_band_correct"])
    if n == 0 or s["previous_threshold"] == s["threshold"]:
        return []
    lo, hi = wilson(k, n)
    below = s["previous_threshold"] < s["theoretical"]
    bound = f"lower bound {f3(lo)}" if below else f"upper bound {f3(hi)}"
    verb = "lower" if below else "raise"
    return [
        f"At {COST_FALSE_MERGE:g}:1 the bare cost minimum would {verb} the threshold to "
        f"{f3(s['previous_threshold'])}, which changes the decision on {n} training rows "
        f"({k} of them right links). Their 95% Wilson {bound} does not clear break-even "
        f"{f3(s['theoretical'])}, so the training rows do not prove the move pays.",
        "",
    ]


def _badge_row(table: pd.DataFrame, badge: str) -> dict:
    return table[table["badge"] == badge].iloc[0].to_dict()


def summary_lines(ev: Evaluation) -> list[str]:
    e, nc, t, r = ev.evaluation, ev.no_city, ev.threshold, ev.territory
    o = e.overall
    hi, me = _badge_row(e.policy_table, "High"), _badge_row(e.policy_table, "Medium")
    sens = ev.sensitivity[ev.sensitivity["ratio"] == COST_FALSE_MERGE].iloc[0]
    return [
        "### Summary (plain English; every list here is SYNTHETIC)",
        "",
        f"- **Evaluation list (SYNTHETIC, MEASURED).** {e.rows} rows from a fresh seed "
        f"({EVALUATION_SEED}), sharing no company with the main list. No choice was made on it. "
        f"Links accepted: {o['links_shown']}, all correct: {o['correct']}, false merges: "
        f"{o['false_merges']}. Precision {pct(o['precision'])} "
        f"({ci(o['precision_lo'], o['precision_hi'])}), recall {pct(o['recall'])} "
        f"({ci(o['recall_lo'], o['recall_hi'])}), F1 {f3(o['f1'])}.",
        f"- **Badges.** High: {int(hi['correct_links'])} of {int(hi['n'])} right; the 95% "
        f"interval starts at {pct(hi['ci_low'], 1)}, so the {pct(hi['target'])} target is "
        f"{verdict_words(hi)}. Medium: {int(me['correct_links'])} of {int(me['n'])} right; the "
        f"{pct(me['target'])} target is {verdict_words(me)}.",
        f"- **Without a city.** With the city column blanked, recall falls to "
        f"{pct(nc.overall['recall'])} and High accounts fall from {e.badges['High']} to "
        f"{nc.badges['High']}. The SYNTHETIC rows copy the true city and website, so the "
        "first number flatters a real CRM.",
        f"- **Merge threshold.** {f3(t['threshold'])}, the break-even point for a "
        f"{COST_FALSE_MERGE:g}:1 cost ratio (ASSUMPTION). The training rows did not prove it "
        f"safe to go lower. On the evaluation list that costs {int(sens['eval_missed'])} missed "
        f"matches and saves {int(sens['eval_false_merges'])} false merges; the previous rule "
        f"(threshold {f3(sens['previous_threshold'])}) would have missed "
        f"{int(sens['previous_eval_missed'])}. This list has no confusable wrong candidates, so "
        "it cannot show what a lower threshold risks.",
        f"- **The 200-row territory (SYNTHETIC).** {r['rows']} rows roll up to "
        f"{r['distinct_buying_entities']} distinct buying entities (true count, known from how "
        f"the list was built: {r['true_distinct_buying_entities']}). "
        f"{r['buying_entities_without_annual_financials']}"
        f" of the {r['resolved_buying_entities']} resolved buying entities have no annual "
        "financials in the sources this tool reads (SEC only; national registries not "
        "checked).",
        "- **What happened to the old held-out split.** It was scored while the matcher was "
        "still changing, and the short-ticker rule was tuned on it. It is now called the "
        "development split and is reported in RESULTS.md only. The evaluation list replaces it.",
        "",
    ]


def results_block(ev: Evaluation | None = None) -> str:
    ev = ev or evaluate()
    acc = pd.read_csv(DERIVED / ACCOUNTS_FILE, dtype={"row_id": str})
    bl = pd.read_csv(EXPORTS / BACKLOG_FILE, dtype={"row_ids": str})
    thin = (EXPORTS / THIN_FILE).read_text("utf-8").splitlines()
    r, t, e, nc = ev.territory, ev.threshold, ev.evaluation, ev.no_city
    by = r["rows_by_split"]
    lines = [
        *summary_lines(ev),
        "### Territory headline (MEASURED on the SYNTHETIC 200-row list)",
        "",
        f"{r['rows']} rows ({by.get('train', 0)} training rows the matcher was fit on, "
        f"{by.get('development', 0)} development rows), {r['distinct_buying_entities']} distinct "
        "buying entities.",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Rows in the messy list | {r['rows']} |",
        f"| Rows resolved (link accepted at or above the threshold) | {r['resolved_rows']} |",
        f"| Buying entities among resolved rows | {r['resolved_buying_entities']} |",
        f"| Unresolved rows, counted one account each | {r['unresolved_rows']} |",
        f"| Distinct buying entities (resolved plus unresolved) | {r['distinct_buying_entities']} |",  # noqa: E501
        f"| True count, known from how the list was built | {r['true_distinct_buying_entities']} |",
        f"| Rows flagged by the roll-up (a subsidiary, or a further row of one buying entity) | "
        f"{r['rows_flagged_by_rollup']} |",
        f"| Rows that add no new buying entity | {r['rows_adding_no_new_buying_entity']} |",
        f"| Buying entities with more than one row | {r['buying_entities_with_several_rows']} |",
        f"| Resolved buying entities with no annual financials in the sources this tool reads | "
        f"{r['buying_entities_without_annual_financials']} of {r['resolved_buying_entities']} |",
        f"| Resolved rows linked to an entity with none (row level) | "
        f"{r['resolved_rows_without_annual_financials']} of {r['resolved_rows']} |",
        f"| Resolved buying entities that file with the SEC but sit outside the fetched pool "
        f"(not counted as missing) | {r['buying_entities_sec_not_fetched']} |",
        "| Badges over all rows (half are training rows, so in-sample) | "
        + ", ".join(f"{b} {n}" for b, n in r["badges"].items())
        + " |",
        "",
        f"### Entity resolution on the evaluation list (MEASURED, {e.rows} SYNTHETIC rows)",
        "",
        "Labels are known by construction, not hand-annotated. 95% Wilson intervals for "
        "precision and recall. The F1 interval is the wider of a 95% bootstrap that resamples "
        "whole buying entities and the F1 of the precision and recall Wilson bounds, so it does "
        "not shrink to a point when every row is right.",
        "",
        *prf_lines([*e.by_class.to_dict("records"), e.overall]),
        "",
        "### Confidence policy (cutoffs from training, precision on the SYNTHETIC evaluation list)",  # noqa: E501
        "",
        f"High: confidence at or above {f3(ev.policy['high_cutoff'])} (target "
        f"{pct(ev.policy['target_high'])}; set by the {ev.policy['high_set_by']}). Medium: at or "
        f"above {f3(ev.policy['medium_cutoff'])} (target {pct(ev.policy['target_medium'])}; set "
        f'by the {ev.policy["medium_set_by"]}). Below Medium the seller sees "Verify before '
        "quoting\" and no facts. A target counts as reached only when the 95% interval's lower "
        "bound reaches it.",
        "",
        *policy_lines(e.policy_table),
        "",
        "### Sensitivity: the SYNTHETIC evaluation list with the city column blanked (MEASURED)",
        "",
        f"Same model and cutoffs. Precision {pct(nc.overall['precision'])}, recall "
        f"{pct(nc.overall['recall'])} ({ci(nc.overall['recall_lo'], nc.overall['recall_hi'])}), "
        f"F1 {f3(nc.overall['f1'])}. Badges: "
        + ", ".join(f"{b} {nc.badges[b]}" for b in nc.badges)
        + " (with the city: "
        + ", ".join(f"{b} {e.badges[b]}" for b in e.badges)
        + ").",
        "",
        "### Merge threshold on the SYNTHETIC lists (ADR 001; chosen on out-of-fold training scores)",  # noqa: E501
        "",
        f"A false merge costs {COST_FALSE_MERGE:g} times a missed match (ASSUMPTION). Chosen "
        f"threshold: {f3(t['threshold'])} (break-even: {f3(t['theoretical'])}). The rule moves "
        "off break-even only when the training rows in between prove it pays (ADR 001). "
        "Evaluation outcomes are reported, never used to choose. The previous rule (lowest "
        "training cost, no evidence test) is shown for comparison.",
        "",
        *band_lines(ev),
        "| Cost ratio | Threshold | Train false merges, missed | Eval false merges, missed | "
        "Eval cost | Previous rule threshold | Previous rule eval false merges, missed | "
        "Previous rule eval cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in ev.sensitivity.to_dict("records"):
        lines.append(
            f"| {s['ratio']:g}:1 | {f3(s['threshold'])} | {s['train_false_merges']}, "
            f"{s['train_missed']} | {s['eval_false_merges']}, {s['eval_missed']} | "
            f"{s['eval_cost']:g} | {f3(s['previous_threshold'])} | "
            f"{s['previous_eval_false_merges']}, {s['previous_eval_missed']} | "
            f"{s['previous_eval_cost']:g} |"
        )
    kp = ev.key_paths
    cov = acc["coverage"].fillna(0)
    resolved = acc[acc["linked_entity_id"].notna()]
    fr = resolved["freshness"].dropna()
    lines += [
        "",
        "Hard-key link probabilities (right links on the training split, counted with one extra "
        "right and one extra wrong link so a small sample cannot reach 100%): "
        + "; ".join(
            f"{k.split(':')[1]} {v['correct']} of {v['n']}, p = {f3(v['probability'])}"
            for k, v in kp.items()
        )
        + ".",
        *key_path_notes(kp, ev.policy["high_cutoff"]),
        "",
        "### Coverage, freshness, confidence (SYNTHETIC 200-row list; three scores, never blended)",  # noqa: E501
        "",
        "| Coverage | Accounts |",
        "|---|---|",
    ]
    for k in range(len(SLOTS), -1, -1):
        v = k / len(SLOTS)
        lines.append(
            f"| {k} of {len(SLOTS)} slots ({pct(v)}) | {int((cov.round(6) == round(v, 6)).sum())} |"
        )
    lines += [
        "",
        f"Freshness over resolved accounts: median {pct(fr.median()) if len(fr) else 'n/a'}, "
        f"all covered slots fresh for {int((fr == 1).sum())} of {len(resolved)}. "
        "Snapshot-recency rules pass by construction in this run, because every snapshot was "
        f"taken after the as-of instant. Confidence: median {f3(acc['confidence'].median())} "
        "over all rows.",
        "",
        "### Top five collect-next gaps (priority-weighted; priority is a SYNTHETIC example)",
        "",
        "| Slots | Gap | Reason | Accounts | Rows | Priority total |",
        "|---|---|---|---|---|---|",
    ]
    for g in top_gaps(bl, 5).to_dict("records"):
        lines.append(
            f"| {g['slots']} | {g['gap']} | {g['reason']} | {g['accounts']} | {g['rows']} | "
            f"{g['priority_total']} |"
        )
    lines += [
        "",
        f"Backlog lines: {len(bl)}. Thin-coverage export rows: {len(thin)}.",
        "",
        "### Pending",
        "",
        "- Model-dependent results: none. This tool calls no language model.",
        "- Human audit of a seeded link sample (`data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv`, "  # noqa: E501
        f"{audit_rows()} links, verdict columns empty): pending human labels. Until a person "
        "fills it in, every accuracy number above rests on labels known by construction.",
        "",
    ]
    return "\n".join(lines)


def appendix(ev: Evaluation | None = None) -> str:
    """Supporting tables, in RESULTS.md only (outside the results block)."""
    ev = ev or evaluate()
    e, d = ev.evaluation, ev.development
    slots = pd.read_csv(DERIVED / SLOTS_FILE)
    lines = [
        "## Appendix (supporting tables; RESULTS.md only)",
        "",
        "### Rows by difficulty class and split (SYNTHETIC)",
        "",
        "| Class | Train | Development | Evaluation |",
        "|---|---|---|---|",
    ]
    for row in ev.splits.to_dict("records"):
        lines.append(
            f"| {row['difficulty_class']} | {row['train']} | {row['development']} | "
            f"{row['evaluation']} |"
        )
    lines += [
        "",
        "### Calibration of link probability (SYNTHETIC evaluation list, top candidate per row)",
        "",
        f"Brier score {f3(e.brier)}; expected calibration error {f3(e.ece)}.",
        "",
        "| Bin | n | Mean predicted | Observed correct (CI) |",
        "|---|---|---|---|",
    ]
    for b in e.calibration.to_dict("records"):
        if not b.get("n"):
            lines.append(f"| {b['bin']} | 0 | n/a | n/a |")
            continue
        lines.append(
            f"| {b['bin']} | {b['n']} | {pct(b['mean_probability'], 1)} | "
            f"{pct(b['observed_correct'], 1)} ({ci(b['observed_ci_low'], b['observed_ci_high'])}) |"
        )
    lines += [
        "",
        "### Development split of the SYNTHETIC list (seen during development; not a clean test)",
        "",
        "The main list's non-training rows. An earlier matcher was scored on them, and the "
        "short-ticker rule was tuned on them. Shown for continuity only.",
        "",
        *prf_lines([*d.by_class.to_dict("records"), d.overall]),
        "",
        *policy_lines(d.policy_table),
        "",
        *universe_lines(),
        f"Entities folded into one company because they share a Wikidata item: "
        f"{ev.twins['entities_folded']} entities in {ev.twins['groups']} groups.",
        "",
        "### Slots per entity linked from the SYNTHETIC 200-row list (facts are real)",
        "",
        "| Slot | Filled | Known none | Missing | Stale (of covered) |",
        "|---|---|---|---|---|",
    ]
    for s in SLOTS:
        sel = slots[slots["slot"] == s]
        lines.append(
            f"| {s} | {int((sel['status'] == 'filled').sum())} | "
            f"{int((sel['status'] == 'known_none').sum())} | {int((sel['status'] == 'missing').sum())} | "  # noqa: E501
            f"{int((sel['fresh'] == False).sum())} |"  # noqa: E712
        )
    et = ev.evaluation_territory
    lines += [
        "",
        f"Slot counts are per linked entity ({slots['entity_id'].nunique()} entities), as of "
        f"{AS_OF.strftime('%Y-%m-%d %H:%M UTC')}.",
        "",
        "### Roll-up on the SYNTHETIC evaluation list",
        "",
        f"{et['rows']} rows, {et['distinct_buying_entities']} distinct buying entities "
        f"(true count: {et['true_distinct_buying_entities']}). Resolved rows whose buying entity "
        f"is the true one: {et['resolved_rows_with_right_buying_entity']} of "
        f"{et['resolved_rows']}. Resolved buying entities with no annual financials in the "
        f"sources this tool reads: {et['buying_entities_without_annual_financials']} of "
        f"{et['resolved_buying_entities']}.",
        "",
    ]
    return "\n".join(lines)


def audit_rows() -> int:
    path = SYNTH / AUDIT_FILE
    return len(pd.read_csv(path)) if path.exists() else 0


def header(sha: str, now: dt.datetime) -> str:
    tools = ", ".join(
        f"{name} {version(name)}" for name in ("splink", "duckdb", "pandas", "pyarrow", "asofkit")
    )
    return "\n".join(
        [
            "# RESULTS",
            "",
            "Generated by `make results`. Do not edit by hand.",
            "",
            f"- git SHA (code the numbers were computed from): `{sha}`",
            f"- seed: {SEED} (main list and fitting); evaluation list seed: {EVALUATION_SEED}",
            f"- generated (UTC): {now.strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"- command: `{COMMAND}`",
            f"- tools: python {platform.python_version()}, {tools}",
            "- model ids: none (no language model is called)",
            f"- as-of instant for scoring: {AS_OF.strftime('%Y-%m-%dT%H:%M:%SZ')}",
            "",
            "All accuracy results are computed on SYNTHETIC lists whose labels are known by "
            "construction, not hand-annotated. The identity records and facts are real public "
            "records.",
            "",
        ]
    )


def wrap(block: str) -> str:
    return f"{START}\n{block}{END}"


def extract(text: str) -> str | None:
    m = re.search(re.escape(START) + r"\n(.*?)" + re.escape(END), text, flags=re.S)
    return m.group(1) if m else None


def results_sha(text: str) -> str:
    m = re.search(r"git SHA \(code the numbers were computed from\): `([^`]+)`", text)
    return m.group(1) if m else "unknown"


def results_generated(text: str) -> str:
    m = re.search(r"generated \(UTC\): (\S+)", text)
    return m.group(1) if m else "unknown"


def write(run_pipeline: bool = True) -> None:
    from territory.report.render import write_site

    sha = git_sha()  # before any output is rewritten, so it names the code state only
    if run_pipeline:
        res = run()
        uni = load_universe()
        bl = backlog(res.accounts, res.slots)
        write_exports(res.accounts, uni, bl)
    ev = evaluate()
    block = results_block(ev)
    now = dt.datetime.now(dt.UTC)
    text = header(sha, now) + "\n" + wrap(block) + "\n\n" + appendix(ev)
    (REPO / "RESULTS.md").write_text(text, "utf-8")
    readme = REPO / "README.md"
    text = readme.read_text("utf-8")
    if extract(text) is None:
        raise SystemExit(f"README.md has no {START} ... {END} block")
    new = re.sub(
        re.escape(START) + r"\n.*?" + re.escape(END), lambda _: wrap(block), text, flags=re.S
    )
    readme.write_text(new, "utf-8")
    write_site(ev, sha, now.strftime("%Y-%m-%dT%H:%M:%SZ"))


def main() -> int:
    write()
    print("wrote RESULTS.md, the README results block, exports, and site/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
