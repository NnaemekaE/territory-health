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
2. Start at the break-even threshold. For calibrated probabilities, accepting a link with
   probability p has expected cost 5 x (1 - p) and rejecting it has expected cost 1 x p.
   Accepting wins when p >= 5/6, about 0.833. The cost ratio sets this point, so the ratio
   always binds.
3. Move off break-even only as far as the training rows prove it pays. Scores are
   out-of-fold: each training row is scored by a model fit on the other four of five folds,
   grouped by buying entity, so a duplicate or a parent-child pair never sits on both sides
   of a fold.
   - Moving down to t accepts the training rows with t <= p < break-even. That is allowed
     only when the 95% Wilson lower bound of their precision is at or above break-even.
   - Moving up to t rejects the rows with break-even <= p < t. That is allowed only when the
     95% Wilson upper bound of their precision is below break-even.
   - Among allowed thresholds, the one with the lowest expected cost
     (5 x false merges + 1 x missed matches) wins; ties go to the point closest to
     break-even, then to the higher one (`territory/resolve/threshold.py`).
4. No evaluation row is used to pick t. Precision, recall, and F1 by difficulty class are
   reported on the evaluation list with intervals.
5. Hard keys (LEI, website domain, ticker) are links too. Their probability is the key
   path's precision on the training split with a Beta(1, 1) prior, so they pass through the
   same threshold. For a training row, that precision is computed on the other folds.
6. Link probabilities are stored at 6 decimals, and the break-even point is rounded the
   same way, so the choice does not depend on the last bit of a platform's math library.

## Why the evidence test

The first version took the lowest expected cost on out-of-fold training scores, with no
test. The training split has few rows with no true match, and they all score near zero, so
the curve shows almost no wrong link at any score. The bare minimum then fell to the lowest
correct link at every cost ratio from 1:1 to 20:1: the stated 5:1 ratio had no effect, and
the threshold equaled one row's score. A reviewer found this. The bare rule is kept as
`empirical_minimum` and reported next to the chosen rule, for comparison only.

With the evidence test, a handful of right links below break-even do not prove the band is
above 5/6, so break-even holds. `RESULTS.md` prints the band the bare rule would accept and
its Wilson lower bound. On a list with more confusable rows the test would let the data move
the threshold, in either direction.

## History: what was seen when

1. The first full run used a different matcher (Splink estimated m by itself, every name
   variant was a training pair, the threshold and the badge cutoffs were fit on in-sample
   scores). That run also scored the then held-out split, so its numbers were seen.
2. The matcher was changed for reasons visible on the training split alone: an exact name
   scored about 0.5, and the in-sample threshold and cutoffs were degenerate. The held-out
   split was scored again.
3. A review then found more problems. The held-out split was renamed the **development
   split**, because it had been seen. The short-ticker rule (a ticker of one or two
   characters needs a typed city or website that agrees) was tuned on it: its two false
   merges were initials that happen to be another company's ticker. Entities on the same
   Wikidata item were folded into one company. The threshold rule above replaced the bare
   cost minimum, decided from the training-split diagnosis.
4. A **fresh evaluation list** was then drawn from the same generator with a new seed
   (`EVALUATION_SEED`), sharing no company, buying entity, Wikidata item, or name with the
   main list. The pipeline scores it after every fitted choice is fixed and never reads its
   labels (a test enforces this). While the code was wired up, one bug was found on that
   run: rounding probabilities to 6 decimals left the 5:1 break-even point unrounded, so a
   key path rated exactly 5/6 fell just below it. Rounding the break-even point too restored
   the rule as written (p >= break-even). No choice was tuned on evaluation outcomes.

## Consequences

- On the evaluation list the rule costs missed matches that the bare minimum would have
  caught, and it saves no false merges there, because that list has no confusable wrong
  candidates. `RESULTS.md` shows both rules' evaluation costs at each ratio. The synthetic
  lists cannot show what a lower threshold risks; a real list with hard negatives can.
- Below the Medium badge the seller sees no facts (ADR 002), so an accepted link below
  Medium does not put facts in front of the seller. It does count toward the buying-entity
  roll-up and the exports.
- Unresolved rows go to the collect-next backlog as "no confident match", where the data
  team sees them.
- `RESULTS.md` shows the threshold and the false-merge and missed-match counts at cost ratios
  1, 2, 5, 10, and 20, so the effect of a different judgment is visible without a rerun.
- The labels are SYNTHETIC and known by construction. The threshold is fit to this list
  only. A real CRM export needs its own labeled sample before the threshold means anything.
