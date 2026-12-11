# territory-health

**The decision this supports.** For which accounts in a territory can a seller trust the
account facts an assistant would show today (is this the right company, and is the record
thin or stale), and what should the data team collect next?

The tool takes a CRM-style territory list and returns which real companies it holds, how
many distinct buying entities it really is, one badge per account for the seller, and a
ranked list of what to collect next. It is built and measured on SYNTHETIC lists. It can
score your own list offline (`make territory`, under Reproduce), but its threshold and badge
cutoffs were fit on SYNTHETIC labels, so treat those results as unmeasured until you label a
sample of your list. This project explores problems in GTM decision systems.

## The 2-minute artifact

Open `site/index.html` in a browser. It is one static file and needs no server or network.
The screenshots below are of that file, taken after `make results`; later runs changed no
number shown in them.

![Seller view: headline, trust-today answer, and the first accounts](docs/img/seller_view.png)

![Ops view: the same accounts with key path, link probability, three scores, and why each badge was given](docs/img/ops_view.png)

- **Headline.** Rows in, distinct buying entities out, and how many have no annual
  financials in the sources this tool reads.
- **Trust today.** How many accounts show facts, and how often those badges were right on
  a separate SYNTHETIC evaluation list. Then the first thing to collect.
- **A 100-account table.** The seller view shows one badge and one instruction per account,
  and the website or LEI that was typed. The ops toggle adds the key path, the link
  probability, the three scores (coverage, freshness, confidence, never blended), and why
  each badge was given.
- **The top five collect-next gaps**, ranked by account priority. One action can close
  several slots.
- **Entity resolution on the evaluation list.** Precision, recall, and F1 by difficulty
  class, the merge threshold and its cost rationale, and calibration.
- **A new-opportunity card.** Pick any row of the list and see it as an empty record and as
  a resolved one.

## What is real and what is not

| Label | Meaning here |
|---|---|
| MEASURED | Produced by `make results` from committed data and code. Only these numbers appear below. |
| SYNTHETIC | The messy lists, their labels, the account priorities, and every result computed on them. |
| ASSUMPTION | A stated default: the 5:1 cost ratio, the badge precision targets, source tiers, snapshot cadences, slot weights, the thin-coverage line. All live in `territory/config.py`. |
| ILLUSTRATIVE | Example output, such as a single card. |
| DRAFT v0.1 | A first version of a standard this repo defines: the four badges and their instructions, the five-slot coverage model, and the eight difficulty classes. None is validated with sellers yet. |
| NOT A CLAIM | Nothing here describes any vendor's product, data, terms, or methods. |

- **Real.** Identity records from SEC EDGAR, GLEIF, and Wikidata: names, identifiers,
  filings, dates, financial facts, and parent relationships, as published.
- **SYNTHETIC.** The messy lists are built by seeded perturbation of real public names in
  eight difficulty classes. Their labels are known by construction, not hand-annotated.
  Real names appear only as strings; no customer list or business relationship is implied.
- **Pending human labels.** `data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv` is a seeded
  sample of links with empty verdict columns for a person to fill in.

## Results (MEASURED, on the SYNTHETIC lists)

Copied from `RESULTS.md` by `make results`. A test fails if the two differ. `RESULTS.md`
also holds the appendix: per-split tables, calibration, the development split, the candidate
universe, and the slots.

<!-- results:start -->
### Summary (plain English; every list here is SYNTHETIC)

- **Evaluation list (SYNTHETIC, MEASURED).** 116 rows from a fresh seed (20261209), sharing no company with the main list. No choice was made on it. Links accepted: 93, all correct: 93, false merges: 0. Precision 100% (96% to 100%), recall 92% (85% to 96%), F1 0.959.
- **Badges.** High: 68 of 68 right; the 95% interval starts at 94.7%, so the 95% target is not confirmed (needs 73 all-correct accounts). Medium: 25 of 25 right; the 80% target is confirmed.
- **Without a city.** With the city column blanked, recall falls to 77% and High accounts fall from 68 to 20. The SYNTHETIC rows copy the true city and website, so the first number flatters a real CRM.
- **Merge threshold.** 0.833, the break-even point for a 5:1 cost ratio (ASSUMPTION). The training rows did not prove it safe to go lower. On the evaluation list that costs 8 missed matches and saves 0 false merges; the previous rule (threshold 0.210) would have missed 0. This list has no confusable wrong candidates, so it cannot show what a lower threshold risks.
- **The 200-row territory (SYNTHETIC).** 200 rows roll up to 180 distinct buying entities (true count, known from how the list was built: 175). 70 of the 137 resolved buying entities have no annual financials in the sources this tool reads (SEC only; national registries not checked).
- **What happened to the old held-out split.** It was scored while the matcher was still changing, and the short-ticker rule was tuned on it. It is now called the development split and is reported in RESULTS.md only. The evaluation list replaces it.

### Territory headline (MEASURED on the SYNTHETIC 200-row list)

200 rows (100 training rows the matcher was fit on, 100 development rows), 180 distinct buying entities.

| Item | Value |
|---|---|
| Rows in the messy list | 200 |
| Rows resolved (link accepted at or above the threshold) | 157 |
| Buying entities among resolved rows | 137 |
| Unresolved rows, counted one account each | 43 |
| Distinct buying entities (resolved plus unresolved) | 180 |
| True count, known from how the list was built | 175 |
| Rows flagged by the roll-up (a subsidiary, or a further row of one buying entity) | 42 |
| Rows that add no new buying entity | 20 |
| Buying entities with more than one row | 20 |
| Resolved buying entities with no annual financials in the sources this tool reads | 70 of 137 |
| Resolved rows linked to an entity with none (row level) | 84 of 157 |
| Resolved buying entities that file with the SEC but sit outside the fetched pool (not counted as missing) | 1 |
| Badges over all rows (half are training rows, so in-sample) | High 113, Medium 44, Verify before quoting 9, No public match 34 |

### Entity resolution on the evaluation list (MEASURED, 116 SYNTHETIC rows)

Labels are known by construction, not hand-annotated. 95% Wilson intervals for precision and recall. The F1 interval is the wider of a 95% bootstrap that resamples whole buying entities and the F1 of the precision and recall Wilson bounds, so it does not shrink to a point when every row is right.

| Class | n | Links accepted | Correct | False merges | Precision (CI) | Recall (CI) | F1 (CI) |
|---|---|---|---|---|---|---|---|
| exact_legal_name | 15 | 15 | 15 | 0 | 100% (80% to 100%) | 100% (80% to 100%) | 1.000 (0.796 to 1.000) |
| ticker_or_abbreviation | 15 | 13 | 13 | 0 | 100% (77% to 100%) | 87% (62% to 96%) | 0.929 (0.688 to 1.000) |
| typo | 15 | 13 | 13 | 0 | 100% (77% to 100%) | 87% (62% to 96%) | 0.929 (0.688 to 1.000) |
| subsidiary | 11 | 10 | 10 | 0 | 100% (72% to 100%) | 91% (62% to 98%) | 0.952 (0.669 to 1.000) |
| private_with_lei | 15 | 14 | 14 | 0 | 100% (78% to 100%) | 93% (70% to 99%) | 0.966 (0.741 to 1.000) |
| non_us | 15 | 14 | 14 | 0 | 100% (78% to 100%) | 93% (70% to 99%) | 0.966 (0.741 to 1.000) |
| duplicate_or_parent_child | 15 | 14 | 14 | 0 | 100% (78% to 100%) | 93% (70% to 99%) | 0.966 (0.741 to 1.000) |
| no_public_match | 15 | 0 | 0 | 0 | n/a (n/a) | n/a (n/a) | n/a (n/a to n/a) |
| all classes | 116 | 93 | 93 | 0 | 100% (96% to 100%) | 92% (85% to 96%) | 0.959 (0.903 to 0.984) |

### Confidence policy (cutoffs from training, precision on the SYNTHETIC evaluation list)

High: confidence at or above 0.950 (target 95%; set by the target). Medium: at or above 0.833 (target 80%; set by the merge threshold). Below Medium the seller sees "Verify before quoting" and no facts. A target counts as reached only when the 95% interval's lower bound reaches it.

| Badge | Accounts | Facts shown | Link precision (CI) | Target reached? | True match existed |
|---|---|---|---|---|---|
| High | 68 | yes | 100% (95% to 100%) | not confirmed (needs 73 all-correct accounts) | 68 |
| Medium | 25 | yes | 100% (87% to 100%) | confirmed | 25 |
| Verify before quoting | 7 | no | not applicable | abstains | 7 |
| No public match | 16 | no | not applicable | abstains | 1 |

### Sensitivity: the SYNTHETIC evaluation list with the city column blanked (MEASURED)

Same model and cutoffs. Precision 100%, recall 77% (68% to 84%), F1 0.872. Badges: High 20, Medium 58, Verify before quoting 17, No public match 21 (with the city: High 68, Medium 25, Verify before quoting 7, No public match 16).

### Merge threshold on the SYNTHETIC lists (ADR 001; chosen on out-of-fold training scores)

A false merge costs 5 times a missed match (ASSUMPTION). Chosen threshold: 0.833 (break-even: 0.833). The rule moves off break-even only when the training rows in between prove it pays (ADR 001). Evaluation outcomes are reported, never used to choose. The previous rule (lowest training cost, no evidence test) is shown for comparison.

At 5:1 the bare cost minimum would lower the threshold to 0.210, which changes the decision on 16 training rows (16 of them right links). Their 95% Wilson lower bound 0.806 does not clear break-even 0.833, so the training rows do not prove the move pays.

| Cost ratio | Threshold | Train false merges, missed | Eval false merges, missed | Eval cost | Previous rule threshold | Previous rule eval false merges, missed | Previous rule eval cost |
|---|---|---|---|---|---|---|---|
| 1:1 | 0.500 | 0, 4 | 0, 1 | 1 | 0.210 | 0, 0 | 0 |
| 2:1 | 0.667 | 0, 6 | 0, 3 | 3 | 0.210 | 0, 0 | 0 |
| 5:1 | 0.833 | 0, 17 | 0, 8 | 8 | 0.210 | 0, 0 | 0 |
| 10:1 | 0.909 | 0, 22 | 0, 25 | 25 | 0.210 | 0, 0 | 0 |
| 20:1 | 0.952 | 0, 49 | 0, 33 | 33 | 0.210 | 0, 0 | 0 |

Hard-key link probabilities (right links on the training split, counted with one extra right and one extra wrong link so a small sample cannot reach 100%): domain 19 of 19, p = 0.952; lei 5 of 5, p = 0.857; ticker 4 of 4, p = 0.833.
A typed LEI or ticker gives Medium at best: its probability is below the High cutoff 0.950 because the training split holds few such rows, not because the key is weak. A typed website reaches High by a thin margin: one wrong link of that kind in training would move every such account to Medium.

### Coverage, freshness, confidence (SYNTHETIC 200-row list; three scores, never blended)

| Coverage | Accounts |
|---|---|
| 5 of 5 slots (100%) | 59 |
| 4 of 5 slots (80%) | 13 |
| 3 of 5 slots (60%) | 1 |
| 2 of 5 slots (40%) | 84 |
| 1 of 5 slots (20%) | 0 |
| 0 of 5 slots (0%) | 43 |

Freshness over resolved accounts: median 100%, all covered slots fresh for 137 of 157. Snapshot-recency rules pass by construction in this run, because every snapshot was taken after the as-of instant. Confidence: median 0.952 over all rows.

### Top five collect-next gaps (priority-weighted; priority is a SYNTHETIC example)

| Slots | Gap | Reason | Accounts | Rows | Priority total |
|---|---|---|---|---|---|
| annual_financials | missing | not an SEC filer; national registries not checked | 82 | 84 | 178 |
| leadership_12m, event_90d | missing | not an SEC filer, so no 8-K stream | 82 | 84 | 178 |
| hierarchy | stale | stale: LEI LAPSED (reporting-exception record) | 12 | 13 | 26 |
| hierarchy | missing | no LEI, so no GLEIF hierarchy | 11 | 13 | 25 |
| hierarchy | stale | stale: relationship LAPSED | 7 | 7 | 15 |

Backlog lines: 329. Thin-coverage export rows: 128.

### Pending

- Model-dependent results: none. This tool calls no language model.
- Human audit of a seeded link sample (`data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv`, 49 links, verdict columns empty): pending human labels. Until a person fills it in, every accuracy number above rests on labels known by construction.
<!-- results:end -->

## Limits

- **The evaluation list is the clean test; the development split is not.** The main list's
  non-training rows were first called held-out. They were scored by an earlier matcher, and
  later the short-ticker rule was tuned on them (ADR 001 gives the order of events). They
  are now called the development split and appear only in the `RESULTS.md` appendix. The
  headline accuracy comes from a second list drawn from the same generator with a new seed,
  sharing no company with the main list, and scored only after the matcher, the threshold
  rule, and the badge cutoffs were fixed. While that scoring was wired up, one bug showed
  on it: a rounding mismatch rejected key paths rated exactly at break-even. The fix restores
  the rule as written; no choice was tuned on evaluation outcomes.
- **Small, self-built truth sets.** Labels are known by construction, not hand-annotated.
  Each class holds at most 25 rows on the main list and 15 on the evaluation list, so
  per-class intervals are wide; the tables give each n.
- **The lists copy the true city and website.** When a SYNTHETIC row has a city or a
  website, it is the true company's own. A real CRM often has neither, or a different
  office. `RESULTS.md` reruns the evaluation list with the city column blanked; recall and
  the High count fall. Expect lower numbers on a real list.
- **No hard negatives.** The SYNTHETIC lists hold few rows whose best candidate is a
  plausible wrong company. They cannot show what a lower threshold would risk, so the
  threshold stays at the break-even point of the 5:1 cost ratio (ADR 001). On the
  evaluation list that costs missed matches and saves no false merges; the threshold table
  shows both.
- **High is not yet confirmed at 95%.** Every High link on the evaluation list was right,
  but the list is too small for the 95% interval to clear the target. The policy table says
  how many all-correct accounts it would take.
- **Typed keys.** A typed LEI or ticker gives Medium at best, and a typed website reaches
  High by a thin margin, because the training split holds few rows of each kind. A ticker
  of one or two characters counts only when a typed city or website agrees with it; longer
  tickers count alone when they point at exactly one entity, and can still be wrong when the
  true company is missing from the ticker file.
- **Same company, two records.** Entities on one Wikidata item are folded into one company.
  Two records of one company that Wikidata does not join stay apart.
- **Synthetic messiness.** Perturbations are rules written for this repo. A real CRM export
  has errors these rules do not produce. Refit the threshold and the badge cutoffs on a
  labeled sample of your own list before trusting its badges.
- **Public and LEI-registered entities only.** Private companies without an LEI cannot be
  matched; they become "No public match" and go to the backlog.
- **A slice, not a registry.** The universe is a seeded slice of SEC registrants, GLEIF
  records in four countries, and Wikidata items. A company outside the slice cannot match.
- **"No annual financials" means none in SEC filings.** National registries such as annual
  accounts filings were not checked. SEC filers outside the fetched pool are counted apart.
- **Freshness cadences.** The 10-K and 20-F deadlines are the SEC's. The snapshot ages for
  identity and 8-K slots are ASSUMPTIONS, and in this run they pass by construction,
  because every snapshot was taken after the as-of instant.
- **No language model.** Nothing here calls one, so no result depends on one.

## Method

1. **Candidate universe** (`territory/universe/`). Wikidata items with a CIK (P5531), an
   LEI (P1278), or an official website (P856); a seeded pool of SEC registrants (submissions
   and XBRL company facts through the vendored `asofkit`, at 2 requests per second); a GLEIF
   slice for the US, GB, DE, and FR with ultimate-parent relationships. Raw responses are
   cached in the gitignored `cache/`. Entities on one Wikidata item are folded into one
   canonical entity (`territory/resolve/twins.py`).
2. **Messy lists** (`territory/messy/`). Eight difficulty classes: exact legal name, ticker
   or abbreviation, typo, subsidiary, private company with an LEI, non-US, duplicate or
   parent-child pair, and no public match. The main list (200 rows) is split into training
   and development rows by buying entity. The evaluation list uses its own seed and shares
   no company with the main list. Excluded companies never enter the universe or a list.
3. **Resolution** (`territory/resolve/`). Hard keys first: a valid LEI, a website domain, or
   a ticker that points at exactly one entity (a short ticker needs a second field that
   agrees). Then Splink (Fellegi-Sunter, on DuckDB) on name (with an initials level),
   country, and city. The model is supervised: m and u are counted on training labels, one
   pair per row against the true entity's closest name variant, with a pseudo-count of 1 per
   level. Each row's candidates are scored together, so two near-identical candidates split
   the probability. Each link stores its probability and its key path.
4. **Threshold** ([ADR 001](docs/adr/001-merge-threshold-cost.md)). A false merge costs 5
   times a missed match (ASSUMPTION), so the break-even point is 5/6. The threshold moves
   off it only when out-of-fold training scores (5 folds, grouped by buying entity) prove
   the move pays, by a Wilson bound on the rows in between.
5. **Roll-up** (`territory/resolve/rollup.py`). Linked rows roll up to their GLEIF ultimate
   parent, using only relationships public by the as-of instant. Every original row is
   kept and flagged with the reason.
6. **Three scores** (`territory/scores/`). Coverage of five slots (identity, latest annual
   financials, leadership change in 12 months, any 8-K event in 90 days, hierarchy);
   freshness of each covered slot against its source's cadence, including 10-K and 20-F
   deadlines; confidence as the weakest step from link to source. Scores use only facts
   public by the as-of instant, checked with asofkit canaries.
7. **Policy** ([ADR 002](docs/adr/002-seller-vs-ops-view.md)). Badge cutoffs are fit on
   out-of-fold training scores, never below their targets, and reported on the evaluation
   list. A target counts as reached only when the 95% interval's lower bound reaches it.
   Below Medium the seller sees "Verify before quoting" and no facts.
8. **Collect next** (`territory/backlog.py`). Missing and stale slots, grouped by the action
   that closes them and ranked by account priority, exported to
   `exports/collect_next_backlog_SYNTHETIC.csv`.
9. **Evaluation** (`territory/evaluate/`). Precision and recall with Wilson intervals; F1
   with a bootstrap that resamples whole buying entities, widened to the F1 of the Wilson
   bounds when every row is right; calibration; the city-blanked rerun. The pipeline never reads the evaluation labels; a test enforces it.

Exports for other tools: `exports/thin_coverage_accounts.jsonl` (schema in
`exports/thin_coverage_accounts.schema.json`): one record per thin or uncertain account with
`raw_name`, `resolved_id_type`, `resolved_id`, `coverage`, `freshness`, `confidence`,
`missing_slots`, `badge`, and `is_synthetic`. The committed file is SYNTHETIC
(`is_synthetic` is true on every record); its name is fixed by the export contract.

More: [DATA_CARD.md](DATA_CARD.md), [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) 0.5.28 or newer. Python 3.12 is pinned.

```
make sync        # install the locked environment
make results     # offline: pipeline, RESULTS.md, README block, exports, site
make ci          # lint, format check, lock check, tests (offline)
make data        # network: refetch the public slice into cache/ (SEC at 2 req/s)
```

Resolve one typed name, offline:

```
make card NAME="Caterpilar Inc" COUNTRY=US
```

Score your own list, offline, with the committed model and policy:

```
make territory LIST=data/local/accounts.csv PRIORITY=data/local/priority.csv
```

The list needs an `account_name` column; `website`, `city`, `country`, `lei`, and `row_id`
are used when present. The priority file is optional (`row_id`, `account_priority`).
Output goes to `data/local/out/`. Git ignores `data/local/`, so your list and its results
stay on your machine. The threshold and badge cutoffs were fit on SYNTHETIC labels, so the
badges on your list are unmeasured until you label a sample of it.

Set `SEC_USER_AGENT`, `GLEIF_USER_AGENT`, or `WIKIDATA_USER_AGENT` to declare your own
User-Agent. The default is `territory-health/0.1 (open-source research prototype)`.

## Data licenses and attribution

SEC EDGAR (public; cite the SEC), GLEIF (CC0), Wikidata (CC0). The SYNTHETIC files are
CC0. Code is MIT. Details: [DATA_LICENSES.md](DATA_LICENSES.md). `vendor/asofkit` is an
unmodified copy of a pinned tag ([VENDORED.md](vendor/asofkit/VENDORED.md)).
