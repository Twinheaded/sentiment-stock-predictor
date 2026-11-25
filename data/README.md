# Data

Where each dataset in `data/` comes from, what is committed, and how to rebuild what isn't.

## Layout

| Path | What | In git? |
|---|---|---|
| `data/raw/fnspid/news/<TICKER>.csv` | FNSPID news rows for 13 symbols (the slice) | No |
| `data/raw/fnspid/prices/IBM.csv`, `KO.csv`, `NVDA.csv` | FNSPID daily prices for the three tickers the project reads, byte for byte (P4) | **Yes** |
| `data/raw/fnspid/prices/<other TICKER>.csv` | FNSPID daily prices for the slice's other symbols | No |
| `data/raw/FNSPID_PRICES.md`, `data/raw/fnspid_prices.sha256` | credit, licence and SHA-256 of the three committed price files (P4) | **Yes** |
| `data/raw/fnspid/_source/full_history.zip` | FNSPID's price archive as downloaded (590 MB) | No |
| `data/raw/fnspid/rejected_rows.csv` | rows the slice tool rejected (none in this run) | No |
| `data/interim/finbert_scores/<TICKER>.csv` | FinBERT score of every article title, **with the titles** (P2) | No |
| `data/processed/daily_sentiment_<TICKER>.csv` | FinBERT scores per trading day for KO and NVDA: counts and means, no text (P2) | **Yes** |
| `data/raw/sentiment_cache/` | Alpha Vantage news and daily scores from 2025. Nothing reads them; the four daily score files were deleted from the repo in P5. The folder may still exist on the original laptop | No |
| `data/raw/data_cache/` | yfinance price cache from 2025. Read by the regression pipeline until P4; P3's recorded numbers used it. No longer read | No |
| `data/raw/stock_data_cache/` | yfinance price cache from 2025. No longer read by the pipeline | No |

What the pipelines read today: the classification pipeline reads
`data/raw/fnspid/prices/` and `data/processed/daily_sentiment_<TICKER>.csv`.
Since P4 the regression pipeline reads `data/raw/fnspid/prices/IBM.csv`, with one repair
(see "The committed price files"). Nothing downloads prices.

`data/raw/` is treated as immutable: nothing edits these files after they are written.

## FNSPID slice (PHI-171)

### Source

- **Dataset:** FNSPID, "Financial News and Stock Price Integration Dataset"
  (Dong, Fan and Peng, 2024, arXiv:2402.06698).
- **Where:** the official Hugging Face dataset `Zihan1004/FNSPID`, at commit
  `bf9189c41527198897d1af3e17b1a0095279fc45` (the dataset's last change was 9 Apr 2024).
  No community copy was used. The dataset has no Parquet version, so the full news file
  was transferred.
- **Access:** open; no account or token needed.
- **Retrieved:** 11 Nov 2026 (AEDT).

### Licence

**CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial), as stated on the dataset
card. This project is non-commercial. The article text belongs to its publishers, so
**no article text and no source file is ever committed**.

Since P4 (PHI-174, Phil's decision of 24 Nov 2026) three price files are committed,
unchanged and with credit: see "The committed price files" below.

### Source files and hashes

SHA-256 computed locally after download, compared with the value Hugging Face publishes
for each file (its Git LFS object id).

| File | Bytes | SHA-256 (local = Hugging Face) | Kept? |
|---|---|---|---|
| `Stock_news/nasdaq_exteral_data.csv` | 23,232,979,597 | `1a7a3eb8e6b97ec19f286f2cfca3371542bddb272ab1eb8f36e33ad98fa5c4da` | No, deleted after the pass |
| `Stock_price/full_history.zip` | 589,525,596 | `03da4fce7ebea90d5715ba3501773d410ae663b617027b338ef000a9955dab91` | Yes, locally, gitignored |

("exteral" is the dataset's own spelling.) The dataset's second news file,
`Stock_news/All_external.csv` (5.73 GB), was not downloaded.

### Slice definition

- **News:** every row of `nasdaq_exteral_data.csv` whose `Stock_symbol`, trimmed and
  upper-cased, is one of
  `AAPL, NVDA, MSFT, GOOGL, AMZN, META, AVGO, TSLA, LLY, GOOG, FB, IBM, KO`.
  All years, all 12 columns, every cell kept as text exactly as it was in the file.
- **Prices:** the archive member `full_history/<ticker>.csv` for each symbol, copied
  byte for byte. Matching ignores case (NVDA's member is `nvda.csv`).
- **Not in the slice:** rows with no symbol (63% of the file) and every other symbol.
  Those are counted, not kept.

### What the run produced (11 Nov 2026)

| | |
|---|---|
| Rows read | 15,549,299 |
| Rows with a symbol (counted) | 5,744,672 across 8,552 symbols |
| Rows with no symbol | 9,804,627 |
| Rows rejected | 0 |
| Check | 5,744,672 + 9,804,627 + 0 = 15,549,299 |

| Symbol | News rows | Price rows | Price dates |
|---|---|---|---|
| AAPL | 9,338 | 10,852 | 1980-12-12 → 2023-12-28 |
| NVDA | 11,862 | 6,275 | 1999-01-22 → 2023-12-28 |
| MSFT | 8,737 | 9,526 | 1986-03-13 → 2023-12-28 |
| GOOGL | 1,754 | 3,932 | 2004-08-19 → 2020-04-01 |
| AMZN | 5,060 | 6,700 | 1997-05-15 → 2023-12-28 |
| META | 0 | no file | — |
| AVGO | 4,156 | 3,624 | 2009-08-06 → 2023-12-28 |
| TSLA | 10,587 | 3,399 | 2010-06-29 → 2023-12-28 |
| LLY | 3,545 | 13,006 | 1972-06-01 → 2023-12-28 |
| GOOG | 9,930 | 4,874 | 2004-08-19 → 2023-12-28 |
| FB | 433 | 2,044 | 2012-05-18 → 2020-07-02 |
| IBM | 1,099 | 15,605 | 1962-01-02 → 2023-12-28 |
| KO | 10,521 | 15,606 | 1962-01-02 → 2023-12-28 |

### Known problems in the source (read before using it)

- **The price files have a seam in 2020.** Each one joins an older download to a newer
  one, and the two halves are on different scales. On 2020-07-06 the `close` of AAPL,
  AMZN, TSLA and GOOG drops 74–95% in one day (a later share split applied to one half
  only), and the `adj close` of MSFT, AVGO, LLY and KO jumps 3–10%. IBM's seam is on
  2020-04-02. NVDA has none. Prices must be repaired or re-sourced before modelling.
- **IBM's seam is in every column, and it makes no jump** (found in P4, 24 Nov 2026).
  Rows before 2020-04-02 are 4.6% too high in `open`, `high`, `low` and `close` and 4.4%
  too low in `volume`: the later rows were restated by 1.046 after IBM's Kyndryl spin-off
  (November 2021) and the earlier rows weren't. The join cancels a real +4.6% move, so
  a "largest one-day change" check doesn't find it. **The forecaster reads those rows
  repaired** (prices ÷ 1.046, volume × 1.046); the file itself is unchanged. See
  `data/raw/FNSPID_PRICES.md`. KO and NVDA have no seam on that date in `open` or `close`
  (checked 25 Nov 2026).
- **Price column order varies by file** (`date,open,…,volume` or `date,volume,open,…`).
  Read by column name. Rows are newest first.
- **The archive carries macOS debris:** 7,694 `__MACOSX/._*` entries that end in `.csv`
  but aren't CSVs. The tool skips them.
- **The news `Date` has no usable time of day:** 99.7% of the slice's rows are stamped
  `00:00:00 UTC`.
- **News coverage is uneven by year,** and article text is mostly absent before 2021.
  See `docs/analysis/fnspid-coverage.md`.

### The committed price files (P4, PHI-174)

`data/raw/fnspid/prices/IBM.csv`, `KO.csv` and `NVDA.csv` are in git so that a clone can
run both pipelines without the 590 MB download. They are FNSPID's files, unchanged.

- **Credit and licence:** FNSPID (Dong, Fan and Peng, 2024, arXiv:2402.06698), from
  `Zihan1004/FNSPID` on Hugging Face, under CC BY-NC 4.0. The full notice is
  `data/raw/FNSPID_PRICES.md`.
- **Byte for byte.** The files have Windows line endings, and Git on Windows would
  otherwise rewrite them. `.gitattributes` holds `data/raw/fnspid/prices/*.csv -text`,
  which tells Git never to convert them. Don't remove it.
- **Hashes** (also in `data/raw/fnspid_prices.sha256`):

| File | Bytes | SHA-256 |
|---|---|---|
| `IBM.csv` | 1,413,853 | `b279e071488ee226ec767b3fa2fbbfc3db6c28fce259a7e72a260f1e650c4e1a` |
| `KO.csv` | 1,549,720 | `7592c8323c0333963d5b78a0f7b799f32ac852625f971bef9f225afd602d6e82` |
| `NVDA.csv` | 684,800 | `4a19bbb6e3017da7cd39e33329fa82f93513783a069ca2c606a350758083c6a1` |

To check them in a clone, from the repo root:

```bash
sha256sum -c data/raw/fnspid_prices.sha256
```

Nothing else under `data/raw/fnspid/` is tracked: no news, no other ticker, no archive.
`tests/test_p4_data.py` checks both the hashes and that.

**IBM.csv is read with one repair** for the seam on 2020-04-02 (rows before it: prices
÷ 1.046, volume × 1.046). The repair is in `configs/config.yaml`
(`regression.price_repair`) and applies only to the file with the hash above; the full
explanation is in `data/raw/FNSPID_PRICES.md`. KO.csv and NVDA.csv are read as they are.

### What is committed

| File | Holds |
|---|---|
| `docs/analysis/fnspid-symbol-year-counts.csv` | articles per symbol per year, for all 8,552 symbols |
| `docs/analysis/fnspid-slice-stats.json` | hashes, transfer times, row counts, the archive's layout |
| `docs/analysis/fnspid-coverage-data.json`, `fnspid-coverage-tables.md` | coverage figures |
| `docs/analysis/fnspid-coverage.md` | the written coverage report |
| `tools/fnspid_slice.py`, `tools/fnspid_slice.yaml`, `tools/fnspid_coverage.py` | the tools and their settings |

None of these holds article text, titles or URLs.

### How to rebuild

Needs about 25 GB free on the drive holding the repo, and the project `.venv`. Run from
the repo root. Nothing is written outside `data/raw/fnspid/` and `docs/analysis/`; the
Hugging Face cache isn't used.

```bash
./.venv/Scripts/python tools/fnspid_slice.py fetch
```

```bash
./.venv/Scripts/python tools/fnspid_slice.py verify
```

```bash
./.venv/Scripts/python tools/fnspid_slice.py slice
```

```bash
./.venv/Scripts/python tools/fnspid_slice.py prices
```

```bash
./.venv/Scripts/python tools/fnspid_slice.py clean-source
```

```bash
./.venv/Scripts/python tools/fnspid_coverage.py
```

`verify` exits with an error if either hash differs from Hugging Face's. `clean-source`
deletes the 23 GB file, and refuses unless the hash match and a reconciled pass are
both on record. On this laptop the transfer took 8 minutes and the pass 131 seconds.

To change the tickers, edit `tools/fnspid_slice.yaml` and rebuild.
`fnspid-symbol-year-counts.csv` shows what every symbol offers before you do.

## FinBERT daily scores (PHI-172)

The classification pipeline's sentiment input, built from the FNSPID slice above.

### Files

| File | Rows | In git? |
|---|---|---|
| `data/processed/daily_sentiment_KO.csv` | 3,521 (every KO trading day, 2010-01-04 to 2023-12-28) | **Yes** |
| `data/processed/daily_sentiment_NVDA.csv` | 3,521 | **Yes** |
| `data/interim/finbert_scores/KO.csv`, `NVDA.csv` | one per article (10,521 and 11,862), **with titles** | No |

Daily file columns: `date`, `article_count`, `sentiment_score`,
`company_article_count`, `company_sentiment_score`. Scores are written to 6 decimal
places. A day with no articles has a count of 0 and an empty score. The files hold no
titles, text or URLs.

### How a score is made

- **Scorer:** FinBERT (`ProsusAI/finbert`, cache revision `4556d13`) and nothing else,
  run offline from the local Hugging Face cache. Score = P(positive) − P(negative).
- **Text:** the article title only, trimmed of surrounding spaces.
- **Repeats:** the same title on the same date counts once (KO 157 removed, NVDA 154).
- **The day rule:** an article feeds the first trading day strictly after its date.
  The trading calendar is the ticker's own FNSPID price file. So Friday, Saturday and
  Sunday articles feed Monday, and nothing dated T is used for T.
- **`sentiment_score`:** the mean score of the day's articles. The `company_` columns
  use only titles that name the company (keyword lists in `configs/config.yaml`).

### What the run produced (12 Nov 2026)

| | KO | NVDA |
|---|---|---|
| Source rows | 10,521 | 11,862 |
| Distinct titles scored | 9,648 | 10,923 |
| Scoring time | 157 s | 178 s |
| Same-date repeats removed | 157 | 154 |
| Feeding a day before the period | 40 | 0 |
| Counted in the daily file | 10,324 | 11,708 |
| Of those, naming the company | 4,138 | 4,639 |
| Trading days with news | 2,995 | 1,737 |
| Trading days with company-naming news | 1,998 | 1,284 |

Check: 10,521 = 10,324 + 157 + 40, and 11,862 = 11,708 + 154 + 0.
A second scoring run of each ticker gave identical scores (largest difference 0.0) and
byte-identical daily files. The counts are in `docs/analysis/p2-scoring-stats.json`.

### How to rebuild

Needs the slice's news and price files for the ticker, and FinBERT in the local
Hugging Face cache (the code never downloads it).

```bash
./.venv/Scripts/python main.py analyze-sentiment
```

```bash
./.venv/Scripts/python main.py analyze-sentiment --ticker NVDA
```

```bash
./.venv/Scripts/python main.py analyze-sentiment --check
```

`--check` scores again and compares with the saved scores without writing anything.

**A fresh clone has the daily files and, since P4, the price files for KO, NVDA and
IBM,** so `train-models` runs from a clone. To rebuild the price files from the source
instead, or to get another ticker's (a 590 MB download):

```bash
./.venv/Scripts/python tools/fnspid_slice.py fetch --only prices
```

```bash
./.venv/Scripts/python tools/fnspid_slice.py verify --only prices
```

```bash
./.venv/Scripts/python tools/fnspid_slice.py prices
```

## Alpha Vantage sentiment (2023–2024): removed

**The pipeline stopped reading these files in P2 (PHI-172, 12 Nov 2026), and P5
(PHI-175, 26 Nov 2026) deleted them from the repo** together with the collector that
downloaded the news (`collect-news`) and the tool that analysed them.

- They were four `daily_sentiment_*.csv` files under `data/raw/sentiment_cache/`: daily
  scores derived from Alpha Vantage's news API in 2025. The free tier returned only recent
  articles (AUD-021), and the key has since been revoked, so they can't be regenerated.
- Commit `2793ac7` is the last one that holds them. `docs/analysis/finbert-vs-ensemble.md`
  was computed from them and stays as a historical record.
- The raw articles were never committed. They exist only on the original laptop, in the
  same folder, which is gitignored whole.
- The project now needs no API key and has no `.env.example`.

## yfinance price caches

**No pipeline reads these since P4 (PHI-174), and no code downloads prices.** Both
pipelines read the committed FNSPID price files.

The caches were downloaded in 2025 and are gitignored, so they exist only on the original
laptop. P3's forecaster numbers (`docs/analysis/p3-regression-*.json`) were measured on
`data/raw/data_cache/IBM_2020-01-01_2023-12-31.csv` and stay as measured. A fresh download
today returns different (re-adjusted) prices, which is why the project stopped using them
(NEW-02 in `PROJECT_CONTEXT.md`).
