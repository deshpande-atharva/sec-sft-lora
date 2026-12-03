# Data sources

All training/eval text is verbatim excerpts from public SEC EDGAR filings.
No text is synthetic. Chunk boundaries are recorded in
`scripts/extract_chunks.py` (file + 1-based line ranges) and per-chunk
provenance (ticker, form, filing date, source URL) is stored in
`data/chunks.jsonl`.

## Filings used

| Ticker | Company | Form | Filed | Source URL |
|---|---|---|---|---|
| ALNY | Alnylam Pharmaceuticals | 10-K | 2026-02-12 | https://www.sec.gov/Archives/edgar/data/1178670/000162828026007497/alny-20251231.htm |
| ALNY | Alnylam Pharmaceuticals | 10-Q | 2026-10-29 | https://www.sec.gov/Archives/edgar/data/1178670/000117867026000076/alny-20260930.htm |
| WVE | Wave Life Sciences | 10-K | 2026-02-26 | https://www.sec.gov/Archives/edgar/data/1631574/000119312526073472/wve-20251231.htm |
| WVE | Wave Life Sciences | 10-Q | 2026-10-27 | https://www.sec.gov/Archives/edgar/data/1631574/000119312526432714/wve-20260930.htm |
| IONS | Ionis Pharmaceuticals | 10-K | 2026-02-26 | https://www.sec.gov/Archives/edgar/data/874015/000087401526000115/form10k.htm |
| ARWR | Arrowhead Pharmaceuticals | 10-K | 2026-11-12 | https://www.sec.gov/Archives/edgar/data/879407/000087940726000078/arwr-20260930.htm |

Filings were downloaded from SEC EDGAR with User-Agent
`Atharva Deshpande deshpande.atha@northeastern.edu`, converted from HTML
to text with BeautifulSoup, and windowed to the drug-pipeline sections
(approved-product and pipeline/program descriptions). The four 10-K
documents are the same filings used by the author's companion projects
(clinic-bot-extraction and sec-rag) for ALNY/WVE, extended here with
Ionis and Arrowhead 10-Ks for a wider drug set.

## Labeling method

Labels were hand-written by reading each excerpt (see
`docs/labeling.md`). The extraction schema (name, aliases,
mechanism_of_action, target, indication, status, clinical_trials,
upcoming_milestones) follows the author's clinic-bot-extraction project.
Every program name (or one of its aliases) must appear verbatim in its
source chunk — enforced by `src/build_dataset.py`. Fields not stated in
the excerpt are labeled as empty string / empty list, never guessed.
Three chunks contain no named drug program (platform description,
risk-factor text, an unnamed bifunctional construct) and are labeled
with an empty program list, teaching the model to return `{"programs": []}`
instead of inventing a drug.

## Split

60 chunks -> 236 examples (4 prompt templates per chunk/program).
Train: 45 chunks / 178 examples. Test: 15 chunks / 58 examples, split by
chunk so no excerpt appears in both. Known limitation: a few drugs appear
in both splits via different excerpts (e.g. olezarsen as TRYNGOLZA in
train and for sHTG in test); the test facts (trials, milestones) are
unseen. See `docs/eval-report.md`.
