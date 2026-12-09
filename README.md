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
Not generated in this commit. `make results` writes this block and `RESULTS.md` (with git SHA, seed, time, and command) together.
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
