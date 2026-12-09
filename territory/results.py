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

import pandas as pd

from territory.backlog import backlog, top_gaps
from territory.config import (
    AS_OF,
    COST_FALSE_MERGE,
    DERIVED,
    EXPORTS,
    PUBLIC,
    REPO,
    SEED,
    SLOTS,
    SYNTH,
)
from territory.evaluate.evaluate import Evaluation, evaluate
from territory.exports import AUDIT_FILE, BACKLOG_FILE, THIN_FILE, write_exports
from territory.pipeline import ACCOUNTS_FILE, SLOTS_FILE, run
from territory.universe.unify import load_universe

START, END = "<!-- results:start -->", "<!-- results:end -->"
COMMAND = "make results  (uv run python -m territory.results)"


def git_sha() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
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


def results_block(ev: Evaluation | None = None) -> str:
    ev = ev or evaluate()
    acc = pd.read_csv(DERIVED / ACCOUNTS_FILE, dtype={"row_id": str})
    bl = pd.read_csv(EXPORTS / BACKLOG_FILE, dtype={"row_ids": str})
    thin = (EXPORTS / THIN_FILE).read_text("utf-8").splitlines()
    r = ev.rollup
    t = ev.threshold
    lines = [
        "### Territory headline (MEASURED on the SYNTHETIC list)",
        "",
        f"{r['rows']} rows, {r['distinct_buying_entities']} distinct buying entities, "
        f"{r['rows_without_public_financial_source']} with no public financial source on record "
        f"({r['resolved_rows_without_public_financial_source']} resolved to an entity with no "
        f"SEC financials, {r['unresolved_rows_without_public_financial_source']} unresolved).",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Rows in the messy list (8 classes of 25) | {r['rows']} |",
        f"| Rows resolved (link accepted at or above the threshold) | {r['resolved_rows']} |",
        f"| Buying entities among resolved rows | {r['resolved_buying_entities']} |",
        f"| Unresolved rows, counted one account each | {r['unresolved_rows']} |",
        f"| Distinct buying entities (resolved plus unresolved) | {r['distinct_buying_entities']} |",  # noqa: E501
        f"| Distinct buying entities built in by the generator | "
        f"{r['true_distinct_buying_entities']} |",
        f"| Resolved rows whose buying entity is the true one | "
        f"{r['resolved_rows_with_right_buying_entity']} of {r['resolved_rows']} |",
        f"| Rows with no public financial source on record (annual financials slot missing) | "
        f"{r['rows_without_public_financial_source']} |",
        f"| ... resolved to an entity with no SEC financials | "
        f"{r['resolved_rows_without_public_financial_source']} |",
        f"| ... unresolved, so no source is known | "
        f"{r['unresolved_rows_without_public_financial_source']} |",
        "",
        *universe_lines(),
        "### Merge threshold (ADR 001; chosen on out-of-fold training scores)",
        "",
        f"A false merge costs {COST_FALSE_MERGE:g} times a missed match (ASSUMPTION). "
        f"Chosen threshold: {f3(t['threshold'])} (break-even for calibrated probabilities: "
        f"{f3(t['theoretical'])}). Training split, out-of-fold, at that threshold: "
        f"{count(t['false_merges'], 'false merge')}, "
        f"{count(t['missed_matches'], 'missed match', 'missed matches')}, "
        f"expected cost {t['cost']:g}.",
        "",
        "| Cost ratio | Threshold | Train false merges | Train missed | "
        "Held-out false merges | Held-out missed |",
        "|---|---|---|---|---|---|",
    ]
    for s in ev.sensitivity.to_dict("records"):
        lines.append(
            f"| {s['ratio']:g}:1 | {f3(s['threshold'])} | {s['train_false_merges']} | "
            f"{s['train_missed']} | {s['heldout_false_merges']} | {s['heldout_missed']} |"
        )
    be = ev.break_even
    lines.append(
        f"| {COST_FALSE_MERGE:g}:1, break-even point, not used (comparison only) | "
        f"{f3(be['threshold'])} | {be['train_false_merges']} | {be['train_missed']} | "
        f"{be['heldout_false_merges']} | {be['heldout_missed']} |"
    )
    kp = ev.key_paths
    lines += [
        "",
        "Hard-key link probabilities (precision on the training split, Beta(1, 1) prior): "
        + "; ".join(
            f"{k.split(':')[1]} {v['correct']} of {v['n']}, p = {f3(v['probability'])}"
            for k, v in kp.items()
        )
        + ".",
        "",
        "### Precision, recall, F1 by difficulty class (held-out split, MEASURED)",
        "",
        "Labels are known by construction, not hand-annotated. 95% Wilson intervals for "
        "precision and recall; 95% bootstrap interval for F1.",
        "",
        "| Class | n | Links accepted | Correct | False merges | Precision (CI) | Recall (CI) | F1 (CI) |",  # noqa: E501
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in [*ev.by_class.to_dict("records"), ev.overall]:
        lines.append(
            f"| {c['class']} | {c['n']} | {c['links_shown']} | {c['correct']} | "
            f"{c['false_merges']} | {pct(c['precision'])} ({ci(c['precision_lo'], c['precision_hi'])}) | "  # noqa: E501
            f"{pct(c['recall'])} ({ci(c['recall_lo'], c['recall_hi'])}) | "
            f"{f3(c['f1'])} ({f3(c['f1_lo'])} to {f3(c['f1_hi'])}) |"
        )
    lines += [
        "",
        "### Calibration of link probability (held-out, top candidate per row)",
        "",
        f"Brier score {f3(ev.brier)}; expected calibration error {f3(ev.ece)}.",
        "",
        "| Bin | n | Mean predicted | Observed correct (CI) |",
        "|---|---|---|---|",
    ]
    for b in ev.calibration.to_dict("records"):
        if not b.get("n"):
            lines.append(f"| {b['bin']} | 0 | n/a | n/a |")
            continue
        lines.append(
            f"| {b['bin']} | {b['n']} | {pct(b['mean_probability'], 1)} | "
            f"{pct(b['observed_correct'], 1)} ({ci(b['observed_ci_low'], b['observed_ci_high'])}) |"
        )
    p = ev.policy
    lines += [
        "",
        "### Confidence policy (cutoffs from training, precision on held-out)",
        "",
        f"High: confidence at or above {f3(p['high_cutoff'])} (target {pct(p['target_high'])}). "
        f"Medium: at or above {f3(p['medium_cutoff'])} (target {pct(p['target_medium'])}). "
        'Below Medium the seller sees "Verify before quoting" and no facts.',
        "",
        "| Badge | Accounts | Facts shown | Link precision (CI) | Meets target | True match existed |",  # noqa: E501
        "|---|---|---|---|---|---|",
    ]
    for row in ev.policy_table.to_dict("records"):
        if row["facts_shown"]:
            prec = f"{pct(row['precision'])} ({ci(row['ci_low'], row['ci_high'])})"
            meets = (
                "no accounts"
                if row["meets_target"] is None
                else ("yes" if row["meets_target"] else "no")
            )
        else:
            prec, meets = "not applicable", "abstains"
        lines.append(
            f"| {row['badge']} | {row['n']} | {'yes' if row['facts_shown'] else 'no'} | {prec} | "
            f"{meets} | {row['true_match_existed']} |"
        )
    cov = acc["coverage"].fillna(0)
    resolved = acc[acc["linked_entity_id"].notna()]
    fr = resolved["freshness"].dropna()
    slots = pd.read_csv(DERIVED / SLOTS_FILE)
    lines += [
        "",
        "### Coverage, freshness, confidence (all 200 rows; three scores, never blended)",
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
        f"Confidence: median {f3(acc['confidence'].median())} over all rows.",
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
    lines += [
        "",
        f"Slot counts are per linked entity ({slots['entity_id'].nunique()} entities), as of "
        f"{AS_OF.strftime('%Y-%m-%d %H:%M UTC')}.",
        "",
        "### Top five collect-next gaps (priority-weighted; priority is a SYNTHETIC example)",
        "",
        "| Slot | Gap | Reason | Accounts | Priority total |",
        "|---|---|---|---|---|",
    ]
    for g in top_gaps(bl, 5).to_dict("records"):
        lines.append(
            f"| {g['slot']} | {g['gap']} | {g['reason']} | {g['accounts']} | {g['priority_total']} |"  # noqa: E501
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
            f"- seed: {SEED}",
            f"- generated (UTC): {now.strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"- command: `{COMMAND}`",
            f"- tools: python {platform.python_version()}, {tools}",
            "- model ids: none (no language model is called)",
            f"- as-of instant for scoring: {AS_OF.strftime('%Y-%m-%dT%H:%M:%SZ')}",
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
    (REPO / "RESULTS.md").write_text(header(sha, now) + "\n" + wrap(block) + "\n", "utf-8")
    readme = REPO / "README.md"
    text = readme.read_text("utf-8")
    if extract(text) is None:
        raise SystemExit(f"README.md has no {START} ... {END} block")
    new = re.sub(
        re.escape(START) + r"\n.*?" + re.escape(END), lambda _: wrap(block), text, flags=re.S
    )
    readme.write_text(new, "utf-8")
    write_site(ev, sha)


def main() -> int:
    write()
    print("wrote RESULTS.md, the README results block, exports, and site/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
