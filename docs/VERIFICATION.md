# Verification log

Facts this build depends on, checked on 2026-12-08. Each entry gives the source, what was
found, and what the code does about it. Counts are not typed here: they come from
`make results` and live in `RESULTS.md` (section "Candidate universe") or in
`data/public/MANIFEST.json`.

## 1. Wikidata property ids

- **Source.** The live Wikidata entity API (`www.wikidata.org/w/api.php`,
  `wbgetentities`), called by `territory.universe.wikidata.verify_properties` during
  `make data`. Labels and datatypes are stored in `data/public/MANIFEST.json` under
  `wikidata.properties_checked`.
- **Found.** P5531 "Central Index Key" (external-id), P1278 "Legal Entity Identifier"
  (external-id), P856 "official website" (url), P414 "stock exchange", P17 "country",
  P749 "parent organization or unit", P127 "owned by", P249 "ticker symbol". The build stops
  if a label does not match.
- **Coverage.** RESULTS.md reports how many CIK items carry an LEI and a website.
- **Data quality.** Some P5531 values are not 10-digit CIKs; they are ignored (count in
  RESULTS.md). One of them was drawn into the seeded SEC pool and has no submissions file
  (`sec.pool_missing_submissions` in the manifest), so the pool holds 399 companies, not
  400. Some items carry more than one CIK, usually an old and a new registrant of the same
  company; the universe keeps one entity per CIK (count in RESULTS.md). Example: Q5501354
  carries CIKs 0001311810 and 0001320854. Both registrants carry the same name, so an
  earlier build split a row's probability between them and counted a link to the older
  one as an error. Matching, the roll-up, and evaluation now fold every set of entities on
  one Wikidata item into one canonical entity (`territory/resolve/twins.py`); the number
  of groups and folded entities is in RESULTS.md.

## 2. Wikimedia refuses the httpx client

- **Source.** Wikimedia User-Agent policy,
  https://foundation.wikimedia.org/wiki/Policy:User-Agent_policy.
- **Observed.** Requests from Python httpx to `query.wikidata.org` got HTTP 403 with a
  "Please respect our robot policy" page, even with a descriptive User-Agent and without
  the default httpx token. Python urllib and curl, sending the same User-Agent, got HTTP 200.
- **Code.** `territory/universe/http.py` uses urllib. The default User-Agent is
  `territory-health/0.1 (open-source research prototype)`; `WIKIDATA_USER_AGENT` overrides
  it. Rate: 0.5 requests per second.

## 3. GLEIF relationship date fields, page limit, and rate limit

- **Source.** Live responses from `https://api.gleif.org/api/v1/lei-records/{lei}/...`
  (cached under `cache/gleif`), and the API documentation at https://api.gleif.org/docs
  (it redirects to a Postman documenter page).
- **Date fields found.**
  - `attributes.relationship.periods`: `startDate`, `endDate`, `type`
    (RELATIONSHIP_PERIOD, ACCOUNTING_PERIOD, DOCUMENT_FILING_PERIOD). Usually a list. At
    least one record serves it as an object keyed by index ("0", "1", "2"): the
    ultimate-parent relationship of LEI 213800XGI5VTUFBD4932. `gleif._periods` accepts
    both shapes.
  - `attributes.registration`: `initialRegistrationDate`, `lastUpdateDate`,
    `nextRenewalDate`, `status` (PUBLISHED or LAPSED for relationships), and
    `corroborationLevel`.
  - `attributes.validFrom` and `validTo`: the validity window of the served record version.
- **Decision.** The API serves only the current version, so the moment a relationship first
  became public is unknown. `known_at` is the later of `lastUpdateDate` and `validFrom`.
  This can only make a hierarchy fact look newer than it is, never older, so the slot model
  stays as-of safe. RESULTS.md counts how often `validFrom` sets `known_at` and how many
  relationships fall after the as-of instant (those are scored as missing).
- **Page limit.** A request for page 176 of a country query (page size 200) returned HTTP
  400: "Deep page-based pagination is not supported beyond 10000 results". The seeded
  country sample therefore draws pages 2 to 50 only, so it samples the first 10,000 records
  of each country in the API's default order, not the whole country.
- **Rate limit.** The API documentation states: "Rate limiting is currently set at 60
  requests, per minute, per user, for all users." The research notes this build started
  from said no official limit was found; that was wrong. The client stays at 0.8 requests
  per second (48 per minute) with no bursts, and a test checks the setting.

## 4. SEC filing deadlines (freshness of annual financials)

- **Source.** SEC Form 10-K, General Instruction A, https://www.sec.gov/files/form10-k.pdf,
  as recorded in the backcast repository's `docs/VERIFICATION.md` at tag `asofkit-v0.1.0`
  (section 4, with the PDF's sha256).
- **Found.** A 10-K is due 60 days after fiscal year end for large accelerated filers, 75
  days for accelerated filers, and 90 days for all other registrants. No 10-Q is filed for
  the fourth fiscal quarter.
- **Code.** `territory/scores/freshness.py` maps the submissions `category` field to a filer
  status (`territory/universe/sec.py`, `filer_status`) and expects the latest fiscal year
  whose deadline has passed by the as-of instant, with 14 days of tolerance for 52/53-week
  fiscal years.

## 5. 8-K items (leadership and event slots)

- **Source.** SEC Form 8-K, https://www.sec.gov/files/form8-k.pdf. Item 5.02 covers the
  departure, election, or appointment of directors and certain officers. General
  Instruction B.1 sets the due date at four business days after the event.
- **Code.** `leadership_12m` uses Item 5.02 rows; `event_90d` uses any 8-K item row. Item
  rows and their `known_at` come from asofkit (acceptance time, or 6:00 a.m. ET on the filing
  date when accepted after the cutoff; see the backcast verification log). An SEC 8-K filer
  with no qualifying row is "known none", not missing. The 8-K snapshot counts as fresh for 7
  days (ASSUMPTION).

## 6. SEC access, ticker file, and submission fields

- **Source.** https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
  (declared User-Agent; at most 10 requests per second).
- **Observed.** During development a plain curl request to
  `https://www.sec.gov/files/company_tickers.json` got HTTP 403. In the recorded build, the
  same URL answered HTTP 200 to asofkit's EdgarClient with the generic User-Agent
  (`sec.ticker_file_outcome` in the manifest). The backcast build on the same day recorded a
  403 from `www.sec.gov` for an undeclared tool. The code handles both: when the file is
  refused, the universe falls back to Wikidata CIK items and RESULTS.md says so.
- **Ticker file retrieval time.** Registrants known only from the ticker file have no
  submissions snapshot. Their identity slot takes its age from the ticker file's own
  retrieval time (`sec.ticker_file_retrieved_at` in the manifest), read from the cache. An
  earlier build left that time empty, which marked those identity slots stale.
- **Submission fields.** The `website` field was empty for every pool company and `lei` was
  rare (counts in RESULTS.md). Website domains therefore come from Wikidata P856.
- **Code.** All SEC requests go through the vendored asofkit EdgarClient at 2 requests per
  second, with `SEC_USER_AGENT` or the generic default, and a disk cache.

## 7. Exclusions and blocked names

- A fixed set of companies, with their known subsidiaries, never enters the universe, the
  messy lists, or the site. The set is not committed: `territory/text.py` reads it as
  sha256 digests of normalized names from a local file (`TERRITORY_PRIVATE_DIGESTS`, or
  `data/local/private_digests.txt`). Without that file a rebuild keeps those names.
  A name matches when any run of one to three of its normalized words hashes to a digest.
  To check a candidate name, normalize it with `territory.text.norm_name` and compare its
  digest. `territory/universe/build.py` removes matching names and then
  propagates the exclusion through Wikidata parents (P749, P127) and GLEIF ultimate-parent
  relationships until nothing changes. Counts removed: `excluded_counts` in the manifest.
- GLEIF also registers trusts and other vehicles named after private persons. The messy-list
  generator keeps GLEIF-derived rows only when the name carries a company legal form and no
  personal honorific (`territory/messy/generate.py`, `company_like`).
