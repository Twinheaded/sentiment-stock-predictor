# Sentiment Stock Predictor

A 2025 university coursework project, audited in July 2026 and rebuilt from August to November 2026. It asks two questions of daily stock data. Does the sentiment of news headlines help predict whether a stock closes above its open? Can a neural network forecast the next five closing prices? The 2025 version's reported results did not survive the audit. The rebuild measured both again, on enough data, without leakage, and against rules fixed before any result was seen.

## The finding

**Sentiment has no measurable effect on the direction prediction, and the price forecaster does not beat the naive forecast.**

- **Direction.** A random forest given price features is compared with the same model given those features plus sentiment scores of news headlines. The scores come from FinBERT, a language model trained on financial text. The rule, fixed before any result existed: "sentiment helps" is claimed only if the interval for the accuracy difference (the range the true difference plausibly lies in) excludes zero, and the model with sentiment beats always guessing the more common direction. The interval includes zero.
- **Price forecast.** A GRU network (a kind of neural network for sequences) reads sixty days of prices and indicators and forecasts the next five closes. The naive forecast says each of those days will equal the last known close. The rule, fixed before any result existed: "beats the naive forecast" is claimed only if the network's test error is lower than the naive forecast's on all five seeds. A seed fixes a run's random choices, so five seeds are five trainings. It is lower on none.

## Results

<!-- results:summary:begin (written by tools/readme_results.py from docs/analysis/p2-results-data.json, docs/analysis/p4-regression-honest.json; don't edit by hand) -->
- **Direction (KO, 598 test days).** Without sentiment the model was right on 48.8% of days, with sentiment on 50.8%. Always guessing "down" scores 50.7%. The difference is +2.0 points, with a 95% interval of -1.8 to +6.0. **Verdict: no measurable effect.**
- **Price forecast (IBM, 185 test samples, 5 seeds).** The forecaster's mean error is $2.66 a share. The naive forecast's is $1.96. The forecaster's error is below the naive forecast's on 0 of 5 seeds. **Verdict: does not beat the naive forecast.**

<sub>Source: `docs/analysis/p2-results-data.json` and `docs/analysis/p4-regression-honest.json`, written into this file by `tools/readme_results.py`.</sub> <!-- results:summary:end -->

### Direction: five runs

<!-- results:classification:begin (written by tools/readme_results.py from docs/analysis/p2-results-data.json; don't edit by hand) -->
| Run | Test days | Majority guess | Without sentiment | With sentiment | Difference (95% interval) | Verdict |
|---|---|---|---|---|---|---|
| **Headline:** KO, strict target, all tagged titles | 598 | 50.7% | 48.8% | 50.8% | +2.0 (-1.8 to +6.0) | no measurable effect |
| **Comparison:** the loose target | 598 | 53.0% | 48.5% | 48.0% | -0.5 (-4.3 to +3.5) | no measurable effect |
| **Comparison:** company-naming titles only | 399 | 51.1% | 48.6% | 51.6% | +3.0 (-2.0 to +7.8) | no measurable effect |
| **Comparison:** NVDA with the headline settings | 347 | 54.5% | 47.3% | 50.7% | +3.5 (-2.3 to +9.2) | no measurable effect |
| **Exploratory only:** the dollar-level price features removed | 598 | 50.7% | 50.8% | 51.5% | +0.7 (-3.5 to +5.0) | no measurable effect (exploratory, not a result) |

The three accuracy columns are the share of test days called correctly. The difference is in percentage points, with sentiment minus without. The interval comes from 10,000 paired resamples of the test days.

<sub>Source: `docs/analysis/p2-results-data.json`, written into this file by `tools/readme_results.py`. Full report: [`docs/analysis/p2-results.md`](docs/analysis/p2-results.md).</sub> <!-- results:classification:end -->

The headline run was declared before any result existed. Each comparison changes one thing and is context for the headline. The exploratory run was added after the headline was seen, so it can't change the verdict.

### Price forecast: five seeds, with and without the leaks

<!-- results:forecaster:begin (written by tools/readme_results.py from docs/analysis/p4-regression-as-found.json, docs/analysis/p4-regression-honest.json; don't edit by hand) -->
| Seed | With the leaks (as found) | Without the leaks (honest) | Naive forecast |
|---|---|---|---|
| 42 | $2.28 | $2.65 | $1.96 |
| 43 | $2.29 | $2.63 | $1.96 |
| 44 | $2.43 | $2.49 | $1.96 |
| 45 | $2.46 | $3.03 | $1.96 |
| 46 | $2.30 | $2.48 | $1.96 |
| **Mean** | **$2.35** | **$2.66** | **$1.96** |

Mean absolute error in dollars a share on the test set, over all 5 forecast days. The naive forecast has no seed, so it is one number. Samples (IBM): without the leaks, 660 train, 69 validation and 185 test, with 8 given up at the boundaries. With the leaks, 737 train, 0 validation and the same 185 test.

<sub>Source: `docs/analysis/p4-regression-as-found.json` and `docs/analysis/p4-regression-honest.json`, written into this file by `tools/readme_results.py`. Full report: [`docs/analysis/p4-regression.md`](docs/analysis/p4-regression.md).</sub> <!-- results:forecaster:end -->

## Reproduce it with one command

On Windows with Python 3.12, from the repo root (PowerShell or Git Bash):

```bash
py -3.12 -m venv .venv
./.venv/Scripts/python -m pip install -r requirements.txt
./.venv/Scripts/python main.py reproduce
```

The command runs the headline direction run and the forecaster at its configured seed, from the data committed in this repo. It downloads nothing. It then compares every number with the committed reference log and prints the outcome. A match ends like this:

<!-- results:reproduce:begin (written by tools/readme_results.py from docs/analysis/reproduce-reference.json; don't edit by hand) -->
```text
Reference log: written at git commit 98c131d from a clean tree.
  Input files:     identical (3 file hashes)
  Classification:  identical (48 values, no tolerance)
  Forecaster:      identical (36 values; tolerance $0.01)
RESULT: MATCH
```

<sub>Source: `docs/analysis/reproduce-reference.json`, written into this file by `tools/readme_results.py`.</sub> <!-- results:reproduce:end -->

- **identical** means every compared number equals the reference.
- **within tolerance** means the forecaster's dollar errors are not equal to the reference but differ by no more than the tolerance shown on that line. A neural network can differ in its last digits from one run to the next. The direction numbers have no tolerance.
- Both are a match, and the command exits with code 0. `RESULT: MISMATCH` exits with code 1 and lists the numbers that differ.

## What the 2025 version got wrong, and how it was found

A read-only audit in July 2026 read every source file and ran every pipeline ([`docs/audit/AUDIT_2026-07-25.md`](docs/audit/AUDIT_2026-07-25.md)). It established four things.

- **The old README's results were not produced by the code.** Its tables of metrics did not match what the code printed when it was run.
- **The forecaster leaked test data** in two ways, described in the next section.
- **The direction result rested on 23 test samples** (the audit's count). The news source returned only its most recent articles, so most of the requested period was missing.
- **The 2025 headline can't be reproduced.** The 2025 report said sentiment lifted F1, a score that combines precision and recall, from 0.22 to 0.57. Those two figures came from a run that this code does not reproduce.

## The leak, measured

Leakage means information from the test period reaching the model before it is tested, which makes its error look smaller than it is. The 2025 forecaster had two leaks:

1. **The scalers saw the test period.** The step that rescales every input to a common range was fit on every row, test rows included.
2. **Early stopping watched the test set.** The rule that decides when training stops, and which weights are kept, was scored on the same samples later used to judge the model.

The rebuild fits the scalers on training rows only, stops on a separate validation set, and scores the test set once at the end. Both versions were then run on the same test samples with the same seeds.

<!-- results:leak:begin (written by tools/readme_results.py from docs/analysis/p4-regression-as-found.json, docs/analysis/p4-regression-honest.json; don't edit by hand) -->
With both leaks in place the forecaster's mean test error was $2.35. With the corrected setup it is $2.66. The $0.31 gap, 12% of the honest error, is the combined effect of everything the fix changed: scalers fitted on training rows only, a validation set for early stopping, and gaps at the split boundaries. The validation set and the gaps left 660 training samples instead of 737. The honest error is the higher of the two on 5 of 5 seeds. Even with the leaks, the forecaster's error was below the naive forecast's ($1.96) on 0 of 5 seeds.

<sub>Source: `docs/analysis/p4-regression-as-found.json` and `docs/analysis/p4-regression-honest.json`, written into this file by `tools/readme_results.py`. Full report: [`docs/analysis/p4-regression.md`](docs/analysis/p4-regression.md).</sub> <!-- results:leak:end -->

## The data

- **Source.** News headlines and daily prices come from FNSPID, the Financial News and Stock Price Integration Dataset (Dong, Fan and Peng, 2024, arXiv:2402.06698), from the Hugging Face dataset `Zihan1004/FNSPID`.
- **Licence.** FNSPID is under CC BY-NC 4.0: non-commercial use, with credit. That licence covers the data files, not this repo's code. Credit and file hashes are in [`data/raw/FNSPID_PRICES.md`](data/raw/FNSPID_PRICES.md).
- **Committed.** The three FNSPID price files the project reads (`IBM`, `KO`, `NVDA`), byte for byte, and the daily sentiment files for KO and NVDA in `data/processed/`. A daily file holds one row per trading day with counts and mean scores, and no article text. The forecaster reads the IBM file with one documented correction to its rows from early 2020, where the file joins two downloads on different scales; the committed file is unchanged.
- **Not committed.** The news articles themselves and the score of each article, because they hold third-party text, and FNSPID's source archive, because of its size.
- **Rebuild.** [`data/README.md`](data/README.md) gives the source, the hashes and the steps. `tools/fnspid_slice.py` downloads the dataset and cuts the slice, and `python main.py analyze-sentiment` scores it.

## Limits

- **The price-only baseline is weak.** It scored below the majority guess in the headline run and in all three comparisons. So "sentiment didn't help" means it didn't help this model.
- **"No measurable effect" is not "no effect".** The headline run's interval is compatible with a small decline and with a moderate improvement, so neither can be ruled out on these test sets.
- **The test prices are partly outside the training range.** Both direction models take dollar-level prices as inputs, and many test days closed above anything in the training period. The exploratory run removed those inputs and found no lead.
- **Narrow scope.** Two tickers, one untuned model and one seed for direction. One ticker, one test window of about nine months and overlapping test samples for the forecaster, with no interval. Its five seeds measure the luck of training, not the luck of the data.
- **The forecaster is not bit-for-bit repeatable.** Separate runs of the same seed on the same machine differed in about the seventh decimal place of a dollar. The cause is not known. No reported figure changes, and it is why the one command has a tolerance.
- **The one command was verified on two Windows machines, not on macOS or Linux:** a Windows laptop, on the CPU, in a fresh clone with a new environment; and GitHub's own Windows machine, from a fresh checkout, by `.github/workflows/reproduce.yml`, which runs again on every push to `main`. There the forecaster came out within tolerance, as it sometimes does on the laptop.

## The plot

![IBM closing price over the test period, the forecaster's one-day-ahead predictions, and its five-day forecast](docs/images/backtest_and_forecast.png)

The forecaster at its configured seed. The solid orange line is IBM's actual close on the first forecast day of each test sample, and the dashed line is the network's forecast for that day. The dashed line tracks the actual price because each forecast starts from the latest known close, not because the network forecasts well: the naive forecast has the lower one-day-ahead error on every seed ([`docs/analysis/p4-regression.md`](docs/analysis/p4-regression.md)). The red line starts at the last day of data (2023-12-28) at that day's close and runs through the next five weekdays. The few days between the two are in the data but are not drawn. Made by `python main.py reproduce` in a fresh clone at commit `7dbb31b`, from a clean tree.

## Layout and commands

```text
main.py              the one entry point (python main.py --help lists every verb)
configs/config.yaml  every setting of both pipelines
src/                 sentiment scoring, features, models, evaluation, run logs
tools/               the tools that write the records and reports in docs/analysis/
data/                committed inputs, their credit, and how to rebuild the rest
docs/                analysis/: the records (JSON) and their reports; audit/: the July 2026 audit
tests/               the test suite; it blocks the network while it runs
```

| Command | What it does | Works in a clone |
|---|---|---|
| `python main.py reproduce` | both pipelines, compared with the reference log | yes |
| `python main.py train-models` | the headline direction run | yes |
| `python main.py regression-predict` | trains and scores the forecaster, saves the plot | yes |
| `python main.py regression-test`, `regression-ensemble` | the forecaster's experiment list; the forecaster plus SARIMA, a classical time-series model, on its errors | yes |
| `python main.py analyze-sentiment`, `run-all` | score the news with FinBERT; then train | no: needs the news slice and the FinBERT model |

Run them with the environment's Python, `./.venv/Scripts/python`. `python -m pytest` runs the tests, and `python tools/readme_results.py --check` checks this file's result blocks against the records. Each run that produces a number writes a log and its plots under `artifacts/runs/`, which is not committed. `regression-predict` and `regression-ensemble` save their plot and then open it in a window, and they wait until that window is closed; to run them without a window, set the environment variable `MPLBACKEND=Agg` first. `reproduce` never opens one.

## How it was built, and what's next

Built by Philipus Sanjaya directing Claude Code, an AI coding agent, with each milestone reviewed against written acceptance criteria.

**Next, not done:** feeding the sentiment scores into the price forecaster. Nothing in this repo does that yet.

## More detail

- [`docs/analysis/p2-results.md`](docs/analysis/p2-results.md): the direction runs in full, the verdict rule and their limits.
- [`docs/analysis/p4-regression.md`](docs/analysis/p4-regression.md): the forecaster with and without the leaks, seed by seed and day by day.
- [`docs/analysis/fnspid-coverage.md`](docs/analysis/fnspid-coverage.md): what the dataset covers and why these tickers were chosen.
- [`docs/audit/AUDIT_2026-07-25.md`](docs/audit/AUDIT_2026-07-25.md): the audit of the 2025 version.
