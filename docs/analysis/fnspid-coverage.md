# FNSPID coverage report (PHI-171)

**Question:** does FNSPID hold enough news for our tickers to give a test set that means
something? Today's headline result rests on 23 test days.

**Answer:** yes for Coca-Cola (KO) and Nvidia (NVDA); no for IBM and for most of the
other listed tickers on their own. **Recommendation: go, with KO as the first ticker to
model.** Phil decides. The reasoning, and four problems the next milestone has to handle,
are below.

Written 11 Nov 2026 from a slice taken that day. Every number comes from
`tools/fnspid_coverage.py`; the full tables are in
[fnspid-coverage-tables.md](fnspid-coverage-tables.md) and
[fnspid-coverage-data.json](fnspid-coverage-data.json). Source, licence and hashes are in
[data/README.md](../../data/README.md).

## Terms

- **Article's day:** the calendar date in the article's `Date` cell, as written (UTC).
- **Trading day:** a date that appears in the listed tickers' price files.
- **News day:** a trading day with at least one article for that ticker.
- **Test days:** the last 20% of usable days, in date order, which is how the pipeline
  splits today (`test_size: 0.2`). The projection uses the pipeline's own arithmetic:
  `int((days − 33) × 0.2)`, where 33 is the number of rows the feature step loses to
  indicator windows and lags today (151 merged rows become 118).
- **± (plus-or-minus):** how far a measured accuracy can sit from the truth by chance
  alone, 95% of the time, if the true accuracy is 50%. It is `1.96 × √(0.25 / n)`.
  With 23 test days it is ±20.4 points, which is why today's result can't be read.
- **Majority guess:** always predicting whichever direction was more common. A model has
  to beat this, not 50%.

## 1. What the file holds

| | Rows |
|---|---|
| Read | 15,549,299 |
| With a stock symbol | 5,744,672 (37%), across 8,552 symbols |
| With no symbol | 9,804,627 (63%) |
| Rejected as malformed | 0 |

The three parts add up to the total. A second count with a different parser (pandas)
gave the same total, the same no-symbol count and the same 13 ticker counts.

Only rows with a symbol can be tied to a ticker, so the usable file is about a third of
its advertised size. The symbol rows run from 2009 to 16 Dec 2023. The no-symbol rows
run from 1999 to 2019, and at least 600,000 of them are Russian-language general news
(their `Publisher` cell holds Russian section names).

### The audit's three "known traps", now checked on the whole file

| Trap as described | What the file shows |
|---|---|
| Cyrillic text in a numeric column | **Not found.** The first column (`Unnamed: 0`) is numeric or blank in every row: 0 non-numeric values, 13.1 million blank. Cyrillic text does exist, in `Publisher`, in no-symbol rows. The tool reads every cell as text either way. |
| Many rows with a title but no article or summary | **Confirmed.** 3,252,894 of the 5,744,672 symbol rows (57%) have a title only. |
| No per-ticker files | **Confirmed** for news. Prices do come one file per ticker, inside the zip. |

## 2. Articles per ticker and year

Articles (`·` means none):

| Ticker | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AAPL | · | · | · | · | · | · | · | · | · | · | · | 473 | · | 3,094 | 5,771 | 9,338 |
| NVDA | · | · | 226 | 183 | 144 | 118 | 180 | 337 | 615 | 526 | 508 | 309 | 711 | 2,368 | 5,637 | 11,862 |
| MSFT | · | · | · | · | · | · | · | · | · | · | · | · | · | 2,679 | 6,058 | 8,737 |
| GOOGL | · | · | · | · | · | · | · | · | · | 298 | 767 | 689 | · | · | · | 1,754 |
| AMZN | · | · | · | · | · | · | · | · | · | · | · | 278 | · | · | 4,782 | 5,060 |
| META | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **0** |
| AVGO | · | 10 | 52 | 56 | 87 | 98 | 173 | 351 | 811 | 1,120 | 1,087 | 304 | · | · | 7 | 4,156 |
| TSLA | · | · | · | · | · | · | · | · | · | · | 733 | 1,142 | · | 3,169 | 5,543 | 10,587 |
| LLY | 23 | 149 | 232 | 189 | 151 | 183 | 249 | 251 | 235 | 325 | 1,065 | 486 | · | · | 7 | 3,545 |
| GOOG | · | · | · | · | · | · | · | · | · | 47 | 2,141 | 2,081 | 1,472 | 1,878 | 2,311 | 9,930 |
| FB | · | · | · | · | · | · | · | · | · | · | · | 433 | · | · | · | 433 |
| IBM | · | · | · | · | · | · | · | 106 | 284 | 306 | 222 | 174 | · | · | 7 | 1,099 |
| KO | 40 | 348 | 324 | 489 | 554 | 947 | 786 | 914 | 883 | 783 | 805 | 831 | 556 | 966 | 1,295 | 10,521 |

Trading days with at least one article (a year has about 251 trading days):

| Ticker | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AAPL | · | · | · | · | · | · | · | · | · | · | · | 61 | · | 146 | 241 |
| NVDA | · | · | 93 | 80 | 79 | 46 | 84 | 116 | 183 | 171 | 178 | 95 | 94 | 250 | 241 |
| MSFT | · | · | · | · | · | · | · | · | · | · | · | · | · | 173 | 241 |
| GOOGL | · | · | · | · | · | · | · | · | · | 94 | 221 | 109 | · | · | · |
| AMZN | · | · | · | · | · | · | · | · | · | · | · | 28 | · | · | 192 |
| META | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · |
| AVGO | · | 10 | 30 | 32 | 34 | 41 | 64 | 129 | 216 | 230 | 237 | 93 | · | · | 0 |
| TSLA | · | · | · | · | · | · | · | · | · | · | 124 | 106 | · | 169 | 241 |
| LLY | 14 | 86 | 112 | 89 | 78 | 97 | 101 | 107 | 112 | 133 | 230 | 100 | · | · | 0 |
| GOOG | · | · | · | · | · | · | · | · | · | 25 | 247 | 252 | 247 | 250 | 241 |
| FB | · | · | · | · | · | · | · | · | · | · | · | 74 | · | · | · |
| IBM | · | · | · | · | · | · | · | 44 | 121 | 126 | 103 | 69 | · | · | 0 |
| KO | 29 | 151 | 138 | 188 | 191 | 226 | 230 | 231 | 237 | 225 | 232 | 220 | 195 | 239 | 239 |

What this shows:

- **KO is the only listed ticker with news in every year from 2010 to 2023.** It has
  news on 84% of trading days over that period.
- **NVDA has news in every year from 2011,** but thinly before 2017.
- **IBM is thin and stops in 2020:** 1,099 articles in total, none in 2021–2022, and 7 in
  2023, all on one non-trading day.
- **The largest companies are covered only recently.** AAPL has nothing before 2020 and
  nothing in 2021; MSFT starts in April 2022; AMZN has 2020 and 2023 only.
- **META has no rows at all,** and FB has 433, all in 2020. Meta can't be modelled from
  this file.
- **AVGO, LLY and IBM share a pattern:** steady until 2020, then silence.

### Share of rows with text

The share with article text and the share with a summary are equal for every ticker and
year: summaries exist exactly where article text does.

| Ticker | Article text | Summary | Title only |
|---|---|---|---|
| AAPL | 94.9% | 94.9% | 5.1% |
| NVDA | 73.5% | 73.5% | 26.5% |
| MSFT | 100.0% | 100.0% | 0.0% |
| GOOGL | 0.0% | 0.0% | 100.0% |
| AMZN | 94.5% | 94.5% | 5.5% |
| AVGO | 0.2% | 0.2% | 99.8% |
| TSLA | 82.3% | 82.3% | 17.7% |
| LLY | 0.2% | 0.2% | 99.8% |
| GOOG | 87.9% | 87.9% | 12.1% |
| FB | 0.0% | 0.0% | 100.0% |
| IBM | 0.6% | 0.6% | 99.4% |
| KO | 72.7% | 72.7% | 27.3% |

These totals hide a break in time. **Before 2021 most rows are a title only; from 2021
every row has article text.** NVDA goes from 0% text (2011–2020) to 100% (2021–2023). KO
is the one ticker with text before 2021, rising from 17% in 2010 to 75% in 2020, then
100%. The year-by-year shares are in section 2 of the tables file.

## 3. Articles dated on non-trading days

| Ticker | Articles | On non-trading days | Weekend | Weekday holiday | Share |
|---|---|---|---|---|---|
| AAPL | 9,338 | 933 | 817 | 116 | 10.0% |
| NVDA | 11,862 | 869 | 735 | 134 | 7.3% |
| MSFT | 8,737 | 780 | 672 | 108 | 8.9% |
| GOOGL | 1,754 | 82 | 72 | 10 | 4.7% |
| AMZN | 5,060 | 553 | 499 | 54 | 10.9% |
| META | 0 | 0 | 0 | 0 | n/a |
| AVGO | 4,156 | 211 | 178 | 33 | 5.1% |
| TSLA | 10,587 | 875 | 759 | 116 | 8.3% |
| LLY | 3,545 | 187 | 168 | 19 | 5.3% |
| GOOG | 9,930 | 1,300 | 1,202 | 98 | 13.1% |
| FB | 433 | 20 | 20 | 0 | 4.6% |
| IBM | 1,099 | 37 | 35 | 2 | 3.4% |
| KO | 10,521 | 836 | 747 | 89 | 8.0% |

Between 3% and 13% of a ticker's articles fall on weekends and holidays. Today's pipeline
drops such days (NEW-03). No article is dated after the price data ends.

## 4. The `Date` column

- **Format:** one format in all 77,022 slice rows: `YYYY-MM-DD HH:MM:SS UTC`, for example
  `2023-12-16 23:00:00 UTC`. No row failed to parse.
- **Time zone:** every row says `UTC`. No other label appears.
- **Times of day:** **99.7% of rows are stamped exactly `00:00:00`.** The other 0.3%
  (228 rows) are spread thinly over all 24 hours.

So the column is a date, not a timestamp. It can't say whether an article came out before
or after the market closed that day (16:00 New York time is 20:00 or 21:00 UTC).

**What that means for P2.** If an article dated day D is used to predict the move from
D's close to the next close, the model may be reading news published after D's close, or
news about D's own price move. That is look-ahead. The safe rule is to treat an article
dated D as known only once D is over: use it to predict a move that starts at the next
trading day's open or later. Weekend and holiday articles roll forward to the next
trading day by the same rule. P2 has to choose the exact target; this report only shows
that the timestamp can't settle it.

## 5. Prices

`full_history.zip` layout: 15,387 entries. 7,693 are real price files,
`full_history/<TICKER>.csv`, one per ticker. The other 7,694 are macOS debris under
`__MACOSX/` (files named `._X.csv` that are not CSVs), which the tool skips. 259 real
files have lower-case names (`nvda.csv`). It unpacks to 2.9 GB. Columns are
`date, open, high, low, close, adj close, volume`, but **the column order differs between
files**, and rows are newest first.

| Ticker | Archive member | Rows | First date | Last date |
|---|---|---|---|---|
| AAPL | `full_history/AAPL.csv` | 10,852 | 1980-12-12 | 2023-12-28 |
| NVDA | `full_history/nvda.csv` | 6,275 | 1999-01-22 | 2023-12-28 |
| MSFT | `full_history/MSFT.csv` | 9,526 | 1986-03-13 | 2023-12-28 |
| GOOGL | `full_history/GOOGL.csv` | 3,932 | 2004-08-19 | **2020-04-01** |
| AMZN | `full_history/AMZN.csv` | 6,700 | 1997-05-15 | 2023-12-28 |
| META | none | — | — | — |
| AVGO | `full_history/AVGO.csv` | 3,624 | 2009-08-06 | 2023-12-28 |
| TSLA | `full_history/TSLA.csv` | 3,399 | 2010-06-29 | 2023-12-28 |
| LLY | `full_history/LLY.csv` | 13,006 | 1972-06-01 | 2023-12-28 |
| GOOG | `full_history/GOOG.csv` | 4,874 | 2004-08-19 | 2023-12-28 |
| FB | `full_history/FB.csv` | 2,044 | 2012-05-18 | **2020-07-02** |
| IBM | `full_history/IBM.csv` | 15,605 | 1962-01-02 | 2023-12-28 |
| KO | `full_history/KO.csv` | 15,606 | 1962-01-02 | 2023-12-28 |

No file has duplicate dates. Six files lack one calendar day, 2001-09-12, which is outside
the period used here. GOOGL and FB stop in 2020, and META has no file.

### A seam in the price files (new finding)

Each price file was built by joining an older download to a newer one, and the two halves
are on different scales. Checked from 2010 on:

| Ticker | Break in `close` | Break in `adj close` |
|---|---|---|
| AAPL | 2020-07-06: 364.11 → 93.46 (−74%) | same day |
| AMZN | 2020-07-06: 2,890.30 → 152.85 (−95%) | same day |
| TSLA | 2020-07-06: 1,208.66 → 91.44 (−92%) | same day |
| GOOG | 2020-07-06: 1,464.70 → 74.79 (−95%) | same day |
| MSFT | none | 2020-07-06 (3.2 points) |
| AVGO | none | 2020-07-06 (9.7 points) |
| LLY | none | 2020-07-06 (4.8 points) |
| KO | none | 2020-07-06: 44.88 → 40.64 (−9.5%), while `close` moved +0.8% |
| IBM | hidden, 2020-04-02 | 2020-04-02: 105.14 → 87.25 (−17%) |
| NVDA | none | none |

The four large drops are not market moves. Those companies split their shares after
mid-2020, and only the newer half of each file was adjusted for it. For the dividend
payers the same thing happens in `adj close` only.

**Consequence:** the prices can't be used as they are across 2020. For KO, `close` is
continuous and usable; `adj close` isn't. NVDA is clean in both. For the split tickers the
older half must be rescaled, or the prices taken from another source. That is P2's work.

### IBM against the old cache

The old cache `data/raw/data_cache/IBM_2020-01-01_2023-12-31.csv` has one price column,
`Close`, and no `Adj Close`. Its `Close` is yfinance's dividend-adjusted price as
downloaded in 2025. So both FNSPID columns are compared with that one column, over the
1,005 dates the two share (the old cache also has 2023-12-29; FNSPID ends on 12-28).

| FNSPID column | Largest relative difference | On | FNSPID | Old cache | Largest by year (2020 / 21 / 22 / 23) |
|---|---|---|---|---|---|
| `close` | **34.7%** | 2020-01-13 | 136.60 | 101.44 | 34.7% / 22.3% / 16.5% / 11.0% |
| `adj close` | **33.3%** | 2020-02-26 | 139.75 | 104.86 | 33.3% / 5.7% / 5.7% / 5.7% |

Reading it: after the 2020-04-02 seam, FNSPID's `adj close` sits a steady 5.7% above the
old cache, which is what dividends paid between the two download dates would produce.
Before the seam it is 33% above, because that half of the file isn't adjusted for
anything that happened after mid-2020, including IBM's 2021 spin-off of Kyndryl. The
cause is my reading of the pattern, not something the dataset documents. Either way,
**FNSPID's IBM prices and the old cache are not interchangeable**, and results on one
can't be compared with results on the other.

## 6. Projected test-set size

Period: 2010-01-04 (or the ticker's first price date) to its last price date. Two
projections per ticker:

- **News days:** the pipeline as it works today, which keeps only days that have news.
- **All trading days:** if a later milestone keeps days without news too.

| Series | Period | Trading days | News days | With news | Test days (news days) | ± | Test window starts | Test days (all days) | ± |
|---|---|---|---|---|---|---|---|---|---|
| **KO** | 2010 → 2023 | 3,521 | 2,942 | 83.6% | **581** | 4.1 | 2021-06-15 | 697 | 3.7 |
| **NVDA** | 2010 → 2023 | 3,521 | 1,710 | 48.6% | **335** | 5.3 | 2022-08-17 | 697 | 3.7 |
| Alphabet (GOOGL + GOOG news, GOOG prices) | 2010 → 2023 | 3,521 | 1,333 | 37.9% | 260 | 6.1 | 2022-12-05 | 697 | 3.7 |
| GOOG | 2010 → 2023 | 3,521 | 1,262 | 35.8% | 245 | 6.3 | 2022-12-27 | 697 | 3.7 |
| LLY | 2010 → 2023 | 3,521 | 1,245 | 35.4% | 242 | 6.3 | 2019-05-14 | 697 | 3.7 |
| AVGO | 2010 → 2023 | 3,521 | 1,116 | 31.7% | 216 | 6.7 | 2019-06-25 | 697 | 3.7 |
| TSLA | 2010-06-29 → 2023 | 3,399 | 640 | 18.8% | 121 | 8.9 | 2023-06-27 | 673 | 3.8 |
| IBM | 2010 → 2023 | 3,521 | 463 | 13.2% | 86 | 10.6 | 2019-10-29 | 697 | 3.7 |
| AAPL | 2010 → 2023 | 3,521 | 448 | 12.7% | 83 | 10.8 | 2023-08-21 | 697 | 3.7 |
| MSFT | 2010 → 2023 | 3,521 | 414 | 11.8% | 76 | 11.2 | 2023-08-30 | 697 | 3.7 |
| GOOGL | 2010 → 2020-04-01 | 2,579 | 377 | 14.6% | 68 | 11.9 | 2019-12-20 | 509 | 4.3 |
| AMZN | 2010 → 2023 | 3,521 | 220 | 6.2% | 37 | 16.1 | 2023-10-24 | 697 | 3.7 |
| FB, and Meta (META + FB news, FB prices) | 2012-05-18 → 2020-07-02 | 2,044 | 74 | 3.6% | 8 | 34.6 | 2020-05-27 | 402 | 4.9 |
| META | no news, no prices | — | — | — | — | — | — | — | — |
| **Pooled, one series per company (11)** | | 37,132 | 10,605 | 28.6% | **2,045** | 2.2 | varies | 7,348 | 1.1 |

The ± columns are in percentage points. For comparison, today's 23 test days give ±20.4.

Reading it:

- **Against the yardstick of 300 test days for the first ticker, two pass: KO (581) and
  NVDA (335).** IBM, at 86, doesn't.
- **"All trading days" gives 697 test days for any ticker,** but for most tickers most of
  those days would have no news at all (IBM: 87% of days). Only KO is mostly covered.
- **The pooled figure is optimistic.** Its ±2.2 assumes every test day is independent.
  Stocks move together on the same day, so the true uncertainty is wider. Five series
  supply 1,634 of the 2,045 pooled days (KO, NVDA, Alphabet, LLY, AVGO), and the test
  windows fall in different years (2019 for LLY and AVGO, 2023 for AAPL and MSFT).

## 7. Up days and the majority guess

Over the same period. The last day of each series is left out, since it has no next day.
One day per ticker is wrong because of the price seam (section 5); in about 3,500 days it
moves these shares by less than 0.03 points.

| Series | Up days, whole period | Majority-guess accuracy | Up days in the test window | Majority-guess accuracy in the test window |
|---|---|---|---|---|
| KO | 52.6% | 52.6% | 53.9% | 53.9% |
| NVDA | 52.7% | 52.7% | 54.3% | 54.3% |
| Alphabet | 52.6% | 52.6% | 51.5% | 51.5% |
| GOOG | 52.6% | 52.6% | 52.6% | 52.6% |
| LLY | 53.8% | 53.8% | 53.7% | 53.7% |
| AVGO | 53.5% | 53.5% | 55.1% | 55.1% |
| TSLA | 51.8% | 51.8% | 51.2% | 51.2% |
| IBM | 52.0% | 52.0% | 51.2% | 51.2% |
| AAPL | 52.9% | 52.9% | 60.2% | 60.2% |
| MSFT | 52.2% | 52.2% | 59.2% | 59.2% |
| GOOGL | 52.2% | 52.2% | 52.2% | 52.2% |
| AMZN | 52.7% | 52.7% | 62.2% | 62.2% |
| FB / Meta | 52.8% | 52.8% | 37.5% | 62.5% |

Every ticker closed up on 52–54% of days, so "always guess up" scores 52–54% over the
whole period. In the short test windows of AAPL, MSFT and AMZN (late 2023, a rising
market) it scores 59–62%. **For KO the bar to beat is 53.9%, not 50%.** With ±4.1 points
on 581 test days, a KO model would need roughly 58% accuracy before it is clearly better
than always guessing up.

## 8. Recommendation

**Go, with KO as the first ticker to model.** NVDA is the second choice and a useful
second run. Use the pooled set as a supporting check, not as the headline.

Why KO:

- 581 test days by today's method, almost twice the 300-day yardstick, and 25 times
  today's 23.
- News in every year, on 84% of trading days, so the model isn't trained on one era and
  tested on another by accident of coverage.
- Its `close` price series has no seam.
- It is already one of the project's two tickers, and it isn't one of "today's winners":
  it closed up on 52.6% of days.

What P2 must handle (none of these blocks the decision, all of them change the result):

1. **Repair or replace the prices** across the 2020 seam (section 5).
2. **Score titles for every row.** Article text is missing for most rows before 2021 and
   present for all rows after. KO's test window starts in June 2021, so a model fed article
   text would train on one kind of input and be tested on another. Titles exist in every
   row.
3. **Fix the day mapping** so an article is never used before it could have been read
   (section 4), and roll weekend articles forward instead of dropping them.
4. **Report the majority-guess baseline next to every accuracy figure** (section 7).

What the file can't give us:

- **IBM as the headline ticker.** 86 test days, ending in 2020, on titles only. The
  project's IBM story would have to become a KO story.
- **Meta**, and any long history for AAPL, MSFT or AMZN.

Two options if Phil wants more than this:

- **Another ticker.** `fnspid-symbol-year-counts.csv` lists every symbol. Among the
  largest, GILD, WFC, MRK, MU, MS, QCOM and CMCSA have news in 13 or 14 of the years
  since 2010. Adding one means repeating the transfer (8 minutes) and the pass (2 minutes).
- **The no-symbol rows.** 9.8 million rows carry no symbol, but their titles name
  companies: 9,654 name IBM, 21,507 Apple, 19,963 Microsoft and 3,888 Coca-Cola, mostly
  2007–2016. Matching by company name is a different, noisier method than the dataset's
  own symbols, and those rows aren't in the slice. Noted as a possibility, not proposed.

## 9. Assumptions and limits

- The trading calendar is taken from the price files, not from an exchange calendar. A
  market holiday missing from every listed file would be miscounted; none was seen.
- An article's day is its UTC date. A different mapping (section 4) would move some
  articles by a day and change the news-day counts slightly.
- The 33-row warm-up comes from today's feature set. P2 will change the features, so the
  test-day figures are good to within a few days, not exact.
- The projection keeps today's 20% test share. A different split changes it in proportion.
- Symbols are matched exactly. News filed under a different symbol for the same company
  is only caught where it was listed (GOOG, FB).
- Up-day shares use `adj close`, including its one seam day per ticker.
- Nothing here measures whether sentiment predicts anything. It measures only whether
  there is enough data to find out.
