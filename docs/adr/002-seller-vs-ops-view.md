# ADR 002: One badge for the seller, three scores for the data team

Status: accepted (DRAFT v0.1). Measured values: `RESULTS.md`.

## Context

Each account carries three numbers: coverage (share of five slots that a source covers),
freshness (share of covered slots within their source's cadence), and confidence (the
weakest step on the evidence path from the typed row to the facts). They answer different
questions, and blending them into one score would hide which one is low.

A seller does not need three numbers. A seller needs to know whether to use the facts in
front of them, and what to do if not.

## Decision

- **Seller view.** One badge and one instruction per account.
  - High: use these facts; every one links to its source.
  - Medium: use these facts after confirming the legal name with the customer.
  - Verify before quoting: the match is uncertain, so no facts are shown (the abstain rule).
  - No public match: the record starts empty; ask discovery questions.
- **Ops view.** The same table with the key path, link probability, coverage, freshness,
  confidence, the candidate entity, and why each badge was given in plain words, plus the
  collect-next backlog. On the new-opportunity card, the ops line shows only in the ops view.
- The toggle is one button on the page (`site/index.html`). It changes columns, not data.
- Badges come from confidence only. High and Medium cutoffs are the lowest confidence levels
  whose precision on out-of-fold training scores meets 0.95 and 0.80 (ASSUMPTIONS in
  `territory/config.py`), and never lower than the target itself. So a link the model rates
  at 0.70 is never Medium, even if every training link above 0.70 was right. The policy
  records which term set each cutoff: the target, the merge threshold, or training precision.
  The evaluation list reports each badge's observed precision with a Wilson interval. A
  target counts as reached ("confirmed") only when the interval's lower bound reaches it;
  "not confirmed" means the interval spans the target, with the number of all-correct
  accounts it would take to confirm. A badge that misses is reported as missing, not refit.
- An accepted link below Medium is "Verify before quoting", never "No public match": a
  candidate exists, so the record does not start empty.
- Coverage and freshness never change a badge. They drive the backlog. A High account can
  still have a thin record; the seller sees the facts that exist and nothing else.

## Consequences

- The seller sees no facts below Medium. That costs some correct facts on uncertain links,
  which is the point: an uncertain link is where a false merge hides.
- The data team can trace any badge to its cause in the ops view without reading code.
- The cutoffs are fit on SYNTHETIC labels. On a real list they must be refit on a labeled
  sample of that list.
