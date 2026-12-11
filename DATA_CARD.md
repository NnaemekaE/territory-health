# Data card: the SYNTHETIC territory list

DRAFT v0.1. Counts and rates are in `RESULTS.md`; this card describes how the data is made.

## What it is

A 200-row CRM-style territory list, built to test entity resolution, roll-up to buying
entities, and per-account scoring, plus a separate evaluation list drawn the same way with
its own seed. Each row is a typed account name with the optional
fields a CRM export usually has. Every row is SYNTHETIC. The names are perturbations of
real public names, and real names appear only as strings. No customer list, territory, or
business relationship of any real company is implied.

## Files

| File | Rows | What it holds |
|---|---|---|
| `data/SYNTHETIC/territory_messy_200_SYNTHETIC.csv` | 200 | `row_id`, `account_name`, `website`, `city`, `country`, `lei`, `is_synthetic` |
| `data/SYNTHETIC/labels_SYNTHETIC.csv` | 200 | `difficulty_class`, the true entity id (`true_entity_id`, `true_cik`, `true_lei`, `true_qid`, empty for no match), `true_buying_entity_id`, `pair_row_id` for paired rows, `source_field`, `perturbation`, `split`, `label_origin`, `is_synthetic` |
| `data/SYNTHETIC/account_priority_SYNTHETIC.csv` | 200 | An example account priority (5, 3, or 1) for ranking the backlog. Do not edit it (a test checks it against the generator); put your own priorities under `data/local/`, which git ignores, and pass them to `make territory`. |
| `data/SYNTHETIC/evaluation_messy_SYNTHETIC.csv` | see RESULTS.md | The evaluation list: same columns as the main list, row ids `E001` onward |
| `data/SYNTHETIC/evaluation_labels_SYNTHETIC.csv` | see RESULTS.md | Its labels, same columns as the main labels, `split` = `evaluation` |
| `data/SYNTHETIC/no_match_names_SYNTHETIC.csv` | 40 | Fabricated company names, each with zero GLEIF full-text hits for its coined word |
| `data/SYNTHETIC/human_audit_TEMPLATE_SYNTHETIC.csv` | see RESULTS.md | A seeded sample of links for a person to check. Verdict columns are empty: PENDING HUMAN LABELS. |

The real public records the list is built from are in `data/public/` (see
`DATA_LICENSES.md` and `data/public/MANIFEST.json`).

## How it is built

`make messy` (`territory/messy/generate.py`), seed `SEED` in `territory/config.py`. 25 rows
per class:

| Class | Built from | Perturbation |
|---|---|---|
| exact_legal_name | an active SEC registrant (annual report filed since 2025) | none |
| ticker_or_abbreviation | the same pool | the ticker typed in the name field (15), or the initials of the name (10) |
| typo | SEC registrants (15) and GLEIF entities (10) | one or two character edits (delete, double, substitute, transpose) and a case style |
| subsidiary | a GLEIF entity whose ultimate parent is in the universe and that has no CIK | none, case change, or legal form dropped |
| private_with_lei | a sampled US GLEIF entity with no CIK and no reported parent | case change, sometimes with the legal form dropped; the LEI column is filled more often than in other classes |
| non_us | a GB, DE, or FR GLEIF entity with no parent in the slice | none, case change, or accents folded and legal form shortened |
| duplicate_or_parent_child | another surface form of an entity already in the list (15), or the ultimate parent of a subsidiary row (10) | another registered or common name, a short lower-case form, or the website typed as the name |
| no_public_match | a fabricated name | none |

Rules that apply to every class:

- No entity and no buying entity is drawn twice, except where the class pairs rows on
  purpose (`pair_row_id`).
- GLEIF-derived rows keep only names with a company legal form and no personal honorific,
  so trusts and estates named after private persons stay out.
- A fixed set of companies and their subsidiaries is excluded from the universe and the
  list. The names are not committed: `territory/text.py` reads them as sha256 digests from
  a local file, and a test enforces the filter wherever that file is present.
- The website, city, country, and LEI columns are filled at random with fixed
  probabilities, in mixed styles ("US", "U.S.", "United States"; "www.x.com", "https://x.com/").
- **Copied fields.** When a row has a city, it is the true entity's own city; when it has a
  website, it is the true entity's own domain. Most candidate entities from the SEC ticker
  file carry no city at all, so a typed city that agrees is strong evidence here and much
  weaker in a real CRM. `RESULTS.md` reports the evaluation list a second time with the city
  column blanked, to show how much the results lean on it.

## The evaluation list

`make messy` also draws a second list with `EVALUATION_SEED` and the same generator. It
excludes every entity, buying entity, Wikidata item, and fabricated name the main list used,
so the two lists share no company. Up to 15 rows per class; the subsidiary class can come up
short once the main list's parents are excluded, and then draws from GLEIF entities whose
parent is not an SEC filer. The pipeline scores this list only after every fitted choice is
fixed and never reads its labels.

## Labels

Labels are **known by construction, not hand-annotated**: the generator knows which record
it perturbed. `label_origin` says so on every row. Known weaknesses of such labels:

- A perturbed name can coincide with a different real company. The generator does not
  check for that, so a "wrong" link can be a defensible one. Initials of one company can be
  another company's ticker; the matcher therefore needs a second field that agrees before it
  treats a ticker of one or two characters as a hard key.
- The universe can hold the same company twice (for example an old and a new SEC
  registrant on one Wikidata item). The label names one of them. Matching, the roll-up, and
  evaluation fold every such pair into one canonical entity (`territory/resolve/twins.py`),
  so a link to the twin counts as right.
- No person has reviewed the labels. `human_audit_TEMPLATE_SYNTHETIC.csv` is the place to
  start; until it is filled in, every accuracy number rests on construction-time labels.

## Splits

The main list's rows are split into `train` and `development` by buying entity, so
duplicates and parent-child pairs never straddle the split. The matcher, the threshold, and
the badge cutoffs are fit on training rows only; the threshold and the cutoffs use
out-of-fold scores (5 folds, also grouped by buying entity).

The `development` rows used to be called held-out. They were scored by an earlier matcher,
and the short-ticker rule was tuned on them, so they are not a clean test (ADR 001). The
headline precision, recall, F1, calibration, and badge precision use the separate
evaluation list instead. Per-class counts for all three sets are in `RESULTS.md`.

## Intended use

Testing a resolution and scoring pipeline end to end, and showing the decisions it supports.
Not for estimating accuracy on any real CRM export: real exports carry errors these rules do
not make. Refit and re-measure on a labeled sample of the real list.

## License

CC0 1.0, like the public sources it is drawn from (SEC public information, GLEIF CC0,
Wikidata CC0). Attribution for the sources is in `DATA_LICENSES.md`.
