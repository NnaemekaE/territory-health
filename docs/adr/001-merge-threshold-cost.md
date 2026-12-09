# ADR 001: The merge threshold is a cost decision

Status: accepted (DRAFT v0.1). Measured values: `RESULTS.md`.

## Context

Every messy row gets a best candidate entity and a link probability. A threshold decides
which links are accepted. Two errors are possible:

- **False merge.** The row is linked to the wrong company. The seller then sees the right
  facts on the wrong account. One wrong fact makes the seller doubt every other fact on the
  page, so this is the expensive error.
- **Missed match.** A row that has a true match ends without it. The seller sees an empty
  record and has to look the company up. This costs time, not trust.

## Decision

1. Cost ratio: a false merge costs 5 times a missed match (`COST_FALSE_MERGE = 5`,
   `COST_MISSED_MATCH = 1` in `territory/config.py`). This ratio is an ASSUMPTION, a product
   judgment, not a measurement. Change it in one place.
2. Expected cost at threshold t = 5 x false merges(t) + 1 x missed matches(t), counted on
   out-of-fold scores of the training split of the SYNTHETIC labels. Each training row is
   scored by a model fit on the other four of five folds. Folds are grouped by buying
   entity, so a duplicate or a parent-child pair never sits on both sides of a fold.
3. The threshold is the t with the lowest expected cost. The cost is flat between two
   observed probabilities, so a whole stretch of t can tie. The tie goes to the point of
   that stretch closest to the break-even threshold (below), then to the higher one
   (`territory/resolve/threshold.py`). With no evidence to move, t is the break-even point.
4. The held-out split is never used to pick t. Precision, recall, and F1 by difficulty class
   are reported on it with intervals.
5. Hard keys (LEI, website domain, ticker) are links too. Their probability is the key
   path's precision on the training split with a Beta(1, 1) prior, so they pass through the
   same threshold.

## Why this rule

For calibrated probabilities, accepting a link with probability p has expected cost
5 x (1 - p) and rejecting it has expected cost 1 x p. Accepting wins when p >= 5/6, about
0.833. The empirical minimum on training rows is used because Splink probabilities are not
guaranteed to be calibrated; `RESULTS.md` reports both numbers and the calibration table,
so a reader can see how far apart they are.

Out-of-fold scores are used because the final model is fit on the training rows. Its
in-sample scores separate those rows almost perfectly, which would pull t toward zero for
no real reason.

## History: why the matcher changed, and what was seen when

The first full run used a different matcher: Splink estimated m by itself, every name
variant of the true entity counted as a training pair, and t and the badge cutoffs were
fit on in-sample scores. That run also scored the held-out split, so its numbers were seen.

The matcher was then changed for reasons visible on the training split alone:

- an exact name match scored about 0.5, because variant pairs that do not match exactly
  diluted m;
- the in-sample threshold and the badge cutoffs were degenerate.

The new matcher counts m and u on training labels (one closest-variant pair per row,
pseudo-count 1), folds an initials level into the name comparison, scores a row's
candidate entities together, and picks t and the cutoffs on out-of-fold scores. These
choices were made on training-split diagnostics. The held-out split was then scored once
more. No setting was changed after that second look.

## Consequences

- The empirical t can sit far below the break-even point when the training split shows no
  wrong link in between. The training split has few rows with no true match, so this is
  thin evidence. `RESULTS.md` adds a comparison row: the break-even point applied to the
  training and held-out splits. It is reported, not used.
- Below the Medium badge the seller sees no facts (ADR 002), so a link accepted at a low t
  still does not put facts in front of the seller. It does count toward the buying-entity
  roll-up and the exports.
- Unresolved rows go to the collect-next backlog as "no confident match", where the data
  team sees them.
- `RESULTS.md` shows the threshold and the false-merge and missed-match counts at cost ratios
  1, 2, 5, 10, and 20, so the effect of a different judgment is visible without a rerun.
- The labels are SYNTHETIC and known by construction. The threshold is fit to this list
  only. A real CRM export needs its own labeled sample before the threshold means anything.
