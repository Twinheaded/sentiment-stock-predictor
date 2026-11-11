# Data

Where each dataset in `data/` comes from, what is committed, and how to rebuild what isn't.

## Layout

| Path | What | In git? |
|---|---|---|
| `data/raw/fnspid/news/<TICKER>.csv` | FNSPID news rows for 13 symbols (the slice) | No |
| `data/raw/fnspid/prices/<TICKER>.csv` | FNSPID daily prices for the same symbols | No |
| `data/raw/fnspid/_source/full_history.zip` | FNSPID's price archive as downloaded (590 MB) | No |
| `data/raw/fnspid/rejected_rows.csv` | rows the slice tool rejected (none in this run) | No |
| `data/raw/sentiment_cache/daily_sentiment_*.csv` | derived daily scores from Alpha Vantage news (2023–2024) | **Yes** |
| `data/raw/sentiment_cache/raw_news_*.csv`, `alphavantage_*` | raw Alpha Vantage articles | No |
| `data/raw/data_cache/`, `data/raw/stock_data_cache/` | yfinance price caches from 2025 | No |
| `data/interim/`, `data/processed/` | empty | — |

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
**no article text and no source file is ever committed**; only counts and hashes are.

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
- **Price column order varies by file** (`date,open,…,volume` or `date,volume,open,…`).
  Read by column name. Rows are newest first.
- **The archive carries macOS debris:** 7,694 `__MACOSX/._*` entries that end in `.csv`
  but aren't CSVs. The tool skips them.
- **The news `Date` has no usable time of day:** 99.7% of the slice's rows are stamped
  `00:00:00 UTC`.
- **News coverage is uneven by year,** and article text is mostly absent before 2021.
  See `docs/analysis/fnspid-coverage.md`.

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

## Alpha Vantage sentiment (2023–2024)

The four committed `daily_sentiment_*.csv` files are daily scores derived from Alpha
Vantage's news API in 2025. The free tier returned only recent articles (AUD-021), and
the key has since been revoked, so they can't be regenerated. The raw articles exist only
on the original laptop and are gitignored.

## yfinance price caches

Downloaded in 2025 by the pipeline and gitignored. A fresh download today returns
different (re-adjusted) prices, so results from a clean clone differ (NEW-02 in
`PROJECT_CONTEXT.md`).
