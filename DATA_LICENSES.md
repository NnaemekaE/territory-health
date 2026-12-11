# Data licenses and attribution

Code in this repository is MIT (see `LICENSE`). Data comes only from the sources below.
Raw API responses are cached under `cache/`, which git ignores. The repository commits
derived fields only: identifiers, names, dates, filing accession numbers, links, and
numbers taken from structured XBRL facts. It commits no full filing text.

## Public sources

| Source | What this repo uses | Terms | Attribution |
|---|---|---|---|
| SEC EDGAR: `company_tickers.json`, `submissions/CIK##########.json`, `api/xbrl/companyfacts/CIK##########.json` | CIK, current and former names, SIC, state, fiscal year end, filer category, tickers, website; filing dates, acceptance times, form types, accession numbers, 8-K item numbers; annual revenue, operating income, SG&A, R&D, and capex facts | Public information that may be copied or redistributed, per the SEC privacy and security policy (https://www.sec.gov/about/privacy-information), which asks users to cite the SEC and not to use its seal or logos. Fair access: a declared User-Agent and at most 10 requests per second (https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data). This repo stays at 2 per second and uses no SEC seal or logo. | "Source: U.S. Securities and Exchange Commission, EDGAR." Every committed fact links to its filing or API record. |
| GLEIF LEI records and Level 2 relationship records, `api.gleif.org/api/v1` | LEI, legal and other names, legal and headquarters city and country, entity category and status, registration status and dates, corroboration level, ultimate-parent relationships and their dates, reporting exceptions | CC0 1.0. https://www.gleif.org/en/meta/lei-data-terms-of-use | "Contains LEI data from GLEIF, available under CC0." Links point to `search.gleif.org`. |
| Wikidata, `query.wikidata.org` SPARQL and `www.wikidata.org` entity API | Item ids, labels, CIK (P5531), LEI (P1278), official website (P856), stock exchange (P414), country (P17), parent organization (P749), owned by (P127) | CC0 1.0 for structured data. https://www.wikidata.org/wiki/Wikidata:Licensing. Requests carry a descriptive User-Agent per https://foundation.wikimedia.org/wiki/Policy:User-Agent_policy | "Contains data from Wikidata, available under CC0." |

User-Agent strings come from the environment (`SEC_USER_AGENT`, `GLEIF_USER_AGENT`,
`WIKIDATA_USER_AGENT`). The default is `territory-health/0.1 (open-source research
prototype)`. No personal contact is placed in any request.

## Synthetic data

Every file under `data/SYNTHETIC/`, and every derived file with `SYNTHETIC` in its name,
is SYNTHETIC and released under CC0 1.0. The messy territory list is built by seeded
perturbation of real public names. Real names appear only as strings. No business
relationship, customer list, or territory of any real company is implied. A fixed set of
companies, and their known subsidiaries, are excluded from every list by policy. The list
is kept in a local file that is not committed (`territory/text.py` reads it), and a test
enforces it wherever that file is present.

`exports/thin_coverage_accounts.jsonl` is SYNTHETIC as well (`is_synthetic` is true on every
row). Its file name is fixed by a cross-repository contract, so it does not carry the word.
Running `make territory` on your own list writes the same export with `is_synthetic` false,
under `data/local/out/`, which git ignores.

The fabricated "no public match" names are generated from random syllables and then checked
against GLEIF full-text search; only names with zero hits are kept.

## Sources not used

OpenCorporates (ODbL), Zingg (AGPL), and professional-network data are not used. No
licensed commercial data is used.

## Third-party software

Runtime and development dependencies are permissive (MIT, BSD, Apache-2.0, PSF), plus two
MPL-2.0 packages, a file-level copyleft: `certifi` (runtime, a transitive dependency through
`httpx`) and `hypothesis` (development only). Both are used unmodified. The full list with versions is in `uv.lock`. `vendor/asofkit` is MIT (see
`vendor/asofkit/VENDORED.md`).
