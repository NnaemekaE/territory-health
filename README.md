# territory-health

**The decision this supports.** For which accounts in a territory can a seller trust
AI-generated account facts today, and what should the data team collect next?

Paste a messy CRM territory list. Get back which real companies it holds, how many distinct
buying entities it really is, one confidence badge per account for the seller, and a ranked
list of what to collect next. This project explores problems in GTM decision systems.
DRAFT v0.1.

## The 2-minute artifact

Open `site/index.html` in a browser. It is one static file and needs no server or network.

- **Headline.** Rows in, distinct buying entities out, and how many have no public
  financial source.
- **A 100-account table.** The seller view shows one badge and one instruction per account.
  The ops toggle shows the key path, link probability, and three scores: coverage,
  freshness, and confidence, never blended.
- **The top five collect-next gaps**, ranked by account priority.
- **An entity-resolution box.** Precision, recall, and F1 by difficulty class on the
  held-out split, the chosen merge threshold, and the cost rationale.
- **A new-opportunity card.** The same typed name as an empty record and as a resolved one.

Resolve any typed name from the command line, offline:

```
make card NAME="Caterpilar Inc" COUNTRY=US
```

## What is real and what is not

| Label | Meaning here |
|---|---|
| MEASURED | Produced by `make results` from committed data and code. Only these numbers appear below. |
| SYNTHETIC | The 200-row messy list, its labels, the account priorities, and every result computed on them. |
| ASSUMPTION | A stated default: the 5:1 cost ratio, the badge precision targets, source tiers, snapshot cadences. All live in `territory/config.py`. |
| ILLUSTRATIVE | Example output, such as a single card. |
| NOT A CLAIM | Nothing here describes any vendor's product, data, terms, or methods. |

- **Real.** Identity records from SEC EDGAR, GLEIF, and Wikidata: names, identifiers,
  filings, dates, financial facts, and parent relationships, as published.
- **SYNTHETIC.** The messy list is built by seeded perturbation of real public names in
  eight difficulty classes. Its labels are known by construction, not hand-annotated. Real
  names appear only as strings; no customer list or business relationship is implied.
- **Pending human labels.** `data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv` is a seeded
  sample of links with empty verdict columns for a person to fill in.

## Results (MEASURED, on the SYNTHETIC list)

Copied from `RESULTS.md` by `make results`. A test fails if the two differ.

<!-- results:start -->
### Territory headline (MEASURED on the SYNTHETIC list)

200 rows, 177 distinct buying entities, 122 with no public financial source on record (93 resolved to an entity with no SEC financials, 29 unresolved).

| Item | Value |
|---|---|
| Rows in the messy list (8 classes of 25) | 200 |
| Rows resolved (link accepted at or above the threshold) | 171 |
| Buying entities among resolved rows | 148 |
| Unresolved rows, counted one account each | 29 |
| Distinct buying entities (resolved plus unresolved) | 177 |
| Distinct buying entities built in by the generator | 175 |
| Resolved rows whose buying entity is the true one | 167 of 171 |
| Rows with no public financial source on record (annual financials slot missing) | 122 |
| ... resolved to an entity with no SEC financials | 93 |
| ... unresolved, so no source is known | 29 |

### Candidate universe (MEASURED, real public records)

| Item | Value |
|---|---|
| Entities in the universe | 13916 |
| ... with an SEC CIK | 9995 |
| ... with an LEI | 6057 |
| ... with a Wikidata QID | 3885 |
| SEC pool (submissions and XBRL fetched) | 399 companies |
| SEC ticker file | ok |
| Entities only known from GLEIF | 3764 |
| GLEIF slice: subsidiaries of anchor groups, sampled entities | 2178, 1599 |
| Wikidata items with a CIK (P5531): with an LEI (P1278), with a website (P856) | 3680: 2159 (59%), 3438 (93%) |
| SEC pool companies with a QID, an LEI, a website domain | 399, 251, 378 of 399 |
| SEC submissions that carry an LEI, a website | 2, 0 of 399 |
| Wikidata P5531 values that are not 10-digit CIKs (ignored) | 2 |
| Wikidata items carrying more than one CIK (one entity per CIK) | 91 |
| GLEIF relationships: known_at set by validFrom (not lastUpdateDate) | 2427 of 2429 |
| GLEIF relationships known only after the as-of instant | 1 |

### Merge threshold (ADR 001; chosen on out-of-fold training scores)

A false merge costs 5 times a missed match (ASSUMPTION). Chosen threshold: 0.246 (break-even for calibrated probabilities: 0.833). Training split, out-of-fold, at that threshold: 0 false merges, 1 missed match, expected cost 1.

| Cost ratio | Threshold | Train false merges | Train missed | Held-out false merges | Held-out missed |
|---|---|---|---|---|---|
| 1:1 | 0.246 | 0 | 1 | 4 | 7 |
| 2:1 | 0.246 | 0 | 1 | 4 | 7 |
| 5:1 | 0.246 | 0 | 1 | 4 | 7 |
| 10:1 | 0.246 | 0 | 1 | 4 | 7 |
| 20:1 | 0.246 | 0 | 1 | 4 | 7 |
| 5:1, break-even point, not used (comparison only) | 0.833 | 0 | 10 | 2 | 10 |

Hard-key link probabilities (precision on the training split, Beta(1, 1) prior): domain 18 of 18, p = 0.950; lei 5 of 5, p = 0.857; ticker 5 of 5, p = 0.857.

### Precision, recall, F1 by difficulty class (held-out split, MEASURED)

Labels are known by construction, not hand-annotated. 95% Wilson intervals for precision and recall; 95% bootstrap interval for F1.

| Class | n | Links accepted | Correct | False merges | Precision (CI) | Recall (CI) | F1 (CI) |
|---|---|---|---|---|---|---|---|
| exact_legal_name | 13 | 13 | 12 | 1 | 92% (67% to 99%) | 92% (67% to 99%) | 0.923 (0.769 to 1.000) |
| ticker_or_abbreviation | 13 | 11 | 9 | 2 | 82% (52% to 95%) | 69% (42% to 87%) | 0.750 (0.500 to 0.960) |
| typo | 8 | 7 | 7 | 0 | 100% (65% to 100%) | 88% (53% to 98%) | 0.933 (0.769 to 1.000) |
| subsidiary | 12 | 12 | 12 | 0 | 100% (76% to 100%) | 100% (76% to 100%) | 1.000 (1.000 to 1.000) |
| private_with_lei | 11 | 11 | 11 | 0 | 100% (74% to 100%) | 100% (74% to 100%) | 1.000 (1.000 to 1.000) |
| non_us | 14 | 14 | 14 | 0 | 100% (78% to 100%) | 100% (78% to 100%) | 1.000 (1.000 to 1.000) |
| duplicate_or_parent_child | 13 | 12 | 12 | 0 | 100% (76% to 100%) | 92% (67% to 99%) | 0.960 (0.870 to 1.000) |
| no_public_match | 16 | 1 | 0 | 1 | 0% (0% to 79%) | n/a (n/a) | n/a (n/a to n/a) |
| all classes | 100 | 81 | 77 | 4 | 95% (88% to 98%) | 92% (84% to 96%) | 0.933 (0.880 to 0.976) |

### Calibration of link probability (held-out, top candidate per row)

Brier score 0.036; expected calibration error 0.029.

| Bin | n | Mean predicted | Observed correct (CI) |
|---|---|---|---|
| [0, 0.5) | 20 | 7.2% | 10.0% (3% to 30%) |
| [0.5, 0.8) | 2 | 66.8% | 50.0% (9% to 91%) |
| [0.8, 0.9) | 17 | 85.2% | 88.2% (66% to 97%) |
| [0.9, 0.95) | 10 | 92.5% | 100.0% (72% to 100%) |
| [0.95, 0.99) | 16 | 95.7% | 100.0% (81% to 100%) |
| [0.99, 0.999) | 14 | 99.8% | 100.0% (78% to 100%) |
| [0.999, 1] | 20 | 99.9% | 100.0% (84% to 100%) |

### Confidence policy (cutoffs from training, precision on held-out)

High: confidence at or above 0.950 (target 95%). Medium: at or above 0.800 (target 80%). Below Medium the seller sees "Verify before quoting" and no facts.

| Badge | Accounts | Facts shown | Link precision (CI) | Meets target | True match existed |
|---|---|---|---|---|---|
| High | 50 | yes | 100% (93% to 100%) | yes | 50 |
| Medium | 27 | yes | 93% (77% to 98%) | yes | 27 |
| Verify before quoting | 4 | no | not applicable | abstains | 3 |
| No public match | 19 | no | not applicable | abstains | 4 |

### Coverage, freshness, confidence (all 200 rows; three scores, never blended)

| Coverage | Accounts |
|---|---|
| 5 of 5 slots (100%) | 63 |
| 4 of 5 slots (80%) | 12 |
| 3 of 5 slots (60%) | 3 |
| 2 of 5 slots (40%) | 92 |
| 1 of 5 slots (20%) | 1 |
| 0 of 5 slots (0%) | 29 |

Freshness over resolved accounts: median 100%, all covered slots fresh for 148 of 171. Confidence: median 0.950 over all rows.

| Slot | Filled | Known none | Missing | Stale (of covered) |
|---|---|---|---|---|
| identity | 158 | 0 | 0 | 6 |
| annual_financials | 67 | 0 | 91 | 3 |
| leadership_12m | 55 | 9 | 94 | 0 |
| event_90d | 62 | 2 | 94 | 0 |
| hierarchy | 29 | 118 | 11 | 21 |

Slot counts are per linked entity (158 entities), as of 2026-12-08 00:00 UTC.

### Top five collect-next gaps (priority-weighted; priority is a SYNTHETIC example)

| Slot | Gap | Reason | Accounts | Priority total |
|---|---|---|---|---|
| event_90d | missing | no 8-K stream (not an SEC 8-K filer in the pool) | 94 | 210 |
| leadership_12m | missing | no 8-K stream (not an SEC 8-K filer in the pool) | 94 | 210 |
| annual_financials | missing | no public financial source (not an SEC filer) | 87 | 193 |
| identity | missing | no confident match | 29 | 69 |
| hierarchy | stale | stale: LEI issued (reporting exception) | 14 | 32 |

Backlog lines: 349. Thin-coverage export rows: 129.

### Pending

- Model-dependent results: none. This tool calls no language model.
- Human audit of a seeded link sample (`data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv`, 51 links, verdict columns empty): pending human labels. Until a person fills it in, every accuracy number above rests on labels known by construction.
<!-- results:end -->

## Limits

- **Small, self-built truth set.** 200 rows, labels known by construction. Every rate above
  carries its n and an interval. Each class has 25 rows split between training and
  held-out, so per-class intervals are wide; the table gives each n.
- **Synthetic messiness.** Perturbations are rules written for this repo. A real CRM export
  has errors these rules do not produce. Accuracy here does not transfer to a real list;
  refit the threshold and the badge cutoffs on a labeled sample of that list.
- **Public and LEI-registered entities only.** Private companies without an LEI cannot be
  matched; they become "No public match" and go to the backlog.
- **A slice, not a registry.** The universe is a seeded slice of SEC registrants, GLEIF
  records in four countries, and Wikidata items. A company outside the slice cannot match.
- **Freshness cadences.** The 10-K deadlines are the SEC's. The snapshot ages for identity
  and 8-K slots are ASSUMPTIONS.
- **The held-out split was seen before the matcher was final.** The first full run scored
  the held-out split with an earlier matcher (m estimated by Splink, every name variant as
  a training pair, threshold and badge cutoffs fit on in-sample scores). That matcher was
  then replaced for reasons found on the training split alone (see ADR 001). The held-out
  numbers above are therefore not a first look. They were not used to pick any setting
  after the redesign.
- **The empirical threshold sits far below break-even.** Out-of-fold training scores show
  no wrong link between the chosen threshold and the break-even point, so the cost rule
  moves the threshold down. Few training rows have no true match, so that evidence is thin.
  The comparison row in the threshold table shows what the break-even point would have
  done on the held-out split. The threshold was not changed after that row was seen. Facts
  reach the seller only at Medium or High, so an accepted link below Medium shows no facts.
- **Ambiguous tickers.** A one- or two-letter ticker typed alone is a hard key when it
  points at exactly one entity in the universe. The true company can still be a different
  one outside the ticker file's mapping, and such a link is a false merge at Medium.
- **No language model.** Nothing here calls one, so no result depends on one.

## Method

1. **Candidate universe** (`territory/universe/`). Wikidata items with a CIK (P5531), an
   LEI (P1278), or an official website (P856); a seeded pool of SEC registrants (submissions
   and XBRL company facts through the vendored `asofkit`, at 2 requests per second); a GLEIF
   slice for the US, GB, DE, and FR with ultimate-parent relationships. Raw responses are
   cached in the gitignored `cache/`.
2. **Messy list** (`territory/messy/`). 25 rows in each of eight classes: exact legal name,
   ticker or abbreviation, typo, subsidiary, private company with an LEI, non-US, duplicate
   or parent-child pair, and no public match. Excluded companies never enter the universe
   or the list. The split into training and held-out rows is by buying entity.
3. **Resolution** (`territory/resolve/`). Hard keys first: a valid LEI, a website domain,
   or a ticker that points at exactly one entity. Then Splink (Fellegi-Sunter, on DuckDB)
   on name (with an initials level), country, and city. The model is supervised: m and u
   are counted on training labels, one pair per row against the true entity's closest name
   variant, with a pseudo-count of 1 per level. Each row's candidates are scored together,
   so two near-identical candidate entities split the probability instead of both looking
   certain. Each link stores its probability and its key path.
4. **Threshold** ([ADR 001](docs/adr/001-merge-threshold-cost.md)). A false merge costs 5
   times a missed match (ASSUMPTION). The threshold minimizes expected cost on out-of-fold
   scores of the training split (5 folds, grouped by buying entity). Ties go to the point
   closest to the break-even threshold.
5. **Roll-up** (`territory/resolve/rollup.py`). Linked rows roll up to their GLEIF ultimate
   parent. Every original row is kept and flagged with the reason.
6. **Three scores** (`territory/scores/`). Coverage of five slots (identity, latest annual
   financials, leadership change in 12 months, any 8-K event in 90 days, hierarchy);
   freshness of each covered slot against its source's cadence, including 10-K deadlines
   by filer status; confidence as the weakest step from link to source. Scores use only
   facts public by the as-of instant, checked with asofkit canaries.
7. **Policy** ([ADR 002](docs/adr/002-seller-vs-ops-view.md)). Badge cutoffs are fit on
   out-of-fold training scores and reported on the held-out split. A badge needs both the
   training precision and the link's own confidence to reach its target. Below Medium, the
   seller sees "Verify before quoting" and no facts.
8. **Collect next** (`territory/backlog.py`). Missing and stale slots ranked by account
   priority, exported to `exports/collect_next_backlog_SYNTHETIC.csv`.

Exports for other tools: `exports/thin_coverage_accounts.jsonl` (schema in
`exports/thin_coverage_accounts.schema.json`): one record per thin or uncertain account
with `raw_name`, `resolved_id_type`, `resolved_id`, `coverage`, `freshness`, `confidence`,
`missing_slots`, `badge`, and `is_synthetic`.

More: [DATA_CARD.md](DATA_CARD.md), [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned.

```
make sync        # install the locked environment
make results     # offline: pipeline, RESULTS.md, README block, exports, site
make ci          # lint, format check, tests (offline)
make data        # network: refetch the public slice into cache/ (SEC at 2 req/s)
```

Set `SEC_USER_AGENT`, `GLEIF_USER_AGENT`, or `WIKIDATA_USER_AGENT` to declare your own
User-Agent. The default is `territory-health/0.1 (open-source research prototype)`.

## Data licenses and attribution

SEC EDGAR (public; cite the SEC), GLEIF (CC0), Wikidata (CC0). The SYNTHETIC files are
CC0. Code is MIT. Details: [DATA_LICENSES.md](DATA_LICENSES.md). `vendor/asofkit` is an
unmodified copy of a pinned tag ([VENDORED.md](vendor/asofkit/VENDORED.md)).
