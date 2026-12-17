# PROJECT_CONTEXT — Sentiment Stock Predictor

What this project does, how it works today, and what stands between it and "shipped".
Written by the M0 refresh audit (PHI-166, 8 Nov 2026) against `main` at `2b3f24d`.
It builds on the July audit (`docs/audit/AUDIT_2026-07-25.md`, findings AUD-001 to AUD-022)
and the M3a records (PHI-76). Refresh this file when a milestone closes.

**Updated 11 Nov 2026 by P1 (PHI-171, FNSPID feasibility and slice):** the FNSPID parts of
§8 to §11 now hold measured results, §3 lists the new tools, and two corrections from the
PHI-166 review are applied (§3 split, §4 machine row). P1 changed no pipeline code, so
§5 to §7 stand as written.

**Updated 12 Nov 2026 by P2 (PHI-172, FinBERT-only sentiment on the FNSPID slice):** the
classification pipeline changed. It now models KO on FNSPID data with FinBERT as the only
scorer. §1 to §3 describe the new pipeline, §5 has a P2 status block, and §6 to §11 are
updated where P2 changed a status. The regression pipeline is untouched.
The measured result: **no measurable effect of sentiment** (`docs/analysis/p2-results.md`).

**Updated 18 Nov 2026 by P3 Phase A (PHI-173, classification follow-ups):** AUD-014,
AUD-016 and AUD-019 are fixed (§6), the results report gained the price-range limit and
one exploratory run (§5), and a `.gitattributes` rule now stops Git converting line
endings in `data/processed/*.csv` (§2, Caution). No classification number moved. The
regression pipeline is still as P2 left it; Phases B to D change it.

**Updated 18 Nov 2026 by P3 Phase B (PHI-173, the forecaster measured as found):** the
forecaster now has a seed (`regression.seed`), reports its test error in dollars next to a
naive forecast, and no longer raises the Keras `input_shape` warning (AUD-022). **Both
leaks of AUD-004 are still in place on purpose**: the scaler is fit on every row and early
stopping watches the test set. The as-found numbers are in
`docs/analysis/p3-regression-as-found.json` (§5). Phase C removes the leaks.

**Updated 24 Nov 2026 by P3 Phase C (PHI-173, the leaks fixed):** AUD-004 is fixed. Both
pipelines split through one function (`src/data/splitting.py`); the forecaster's scalers
are fit on training rows only; early stopping and the learning-rate schedule watch a
validation set; each earlier part gives up 4 samples at its boundary; the random-split
option is gone. The Phase B paragraph above describes the state at commit `309a8cb`.
The honest numbers are in `docs/analysis/p3-regression-honest.json` (§5).

**Updated 24 Nov 2026 by P3 Phase D (PHI-173, results):** P3 is closed. The measured
result for the forecaster: **it does not beat the naive forecast** (honest test MAE $2.73
mean over five seeds against $1.80), and the leaks had made its error look $0.37 smaller
(`docs/analysis/p3-regression-leakage.md`). §1 to §3, §5 to §8 and §10 to §11 are updated
where P3 changed them. The harness baseline was then `.baseline/phi173` (since P4:
`.baseline/phi174`).

**Updated 24 Nov 2026 by P4 Phase A (PHI-174, the data in the repo):** the FNSPID price
files for KO, NVDA and IBM are committed, byte for byte, with the dataset's credit and
licence in `data/raw/FNSPID_PRICES.md` and their hashes in `data/raw/fnspid_prices.sha256`.
A clone can now run `train-models` without a download. `.gitattributes` gained two rules
(the price files and the hash file are never line-ending-converted). No classification
number moved.

**Updated 25 Nov 2026 by P4 Phase B (PHI-174, the forecaster on the committed file):**
the forecaster reads `data/raw/fnspid/prices/IBM.csv` through the project's one price
reader (`src/data/prices.py`), with one repair: the 63 rows before 2020-04-02 have
prices divided by 1.046 and volume multiplied by 1.046, because the file joins two
downloads on different scales there (`data/raw/FNSPID_PRICES.md`). The repair is in
`configs/config.yaml` and applies only to that exact file. No code downloads prices;
`yfinance` is no longer imported. The numbers were recorded again on this file
(`docs/analysis/p4-regression.md`): **the forecaster still does not beat the naive
forecast** (honest test MAE $2.66 mean over five seeds against $1.96; below it on
0 of 5 seeds), and the as-found error was $0.31 lower ($2.35), the combined effect of
removing both leaks and the changed train/validation split (660 training samples
instead of 737; wording corrected by PHI-199, 18 Dec 2026). The as-found numbers
come from commit `309a8cb`'s unchanged code reading a derived copy of the same
repaired rows; 49 of its 5,025 input cells are one unit in the last place off, all
training data (report, section 3). P3's numbers stay as measured on the old yfinance
cache. No classification number moved.

**Updated 25 Nov 2026 by P4 Phase C (PHI-174, run logs and plots):** every verb of
`main.py` that produces a number (`analyze-sentiment`, `train-models` and the three
`regression-*` verbs) writes a run log to `artifacts/runs/<date>-<time>_<verb>/run.json`
through one module, `src/run_log.py`: git commit, dirty flag, SHA-256 of every input
file, config, seeds, metrics and runtime. The two forecast plots are saved in the same
folder. The folder is gitignored. `--runs-dir` sends one run's log elsewhere. Forecast
dates are now the next weekdays after the last day of data (AUD-017). No number moved.

**Updated 25 Nov 2026 by P4 Phase D (PHI-174, the one command and hygiene):**
`python main.py reproduce` runs `train-models` and `regression-predict` from the
committed data and compares their numbers with the committed reference log,
`docs/analysis/reproduce-reference.json` (`src/reproduce.py`). Classification must be
identical; the forecaster's dollar errors must be within the tolerance the reference
states ($0.01, `regression.reproduce_tolerance_dollars`). It prints `RESULT: MATCH` or
`RESULT: MISMATCH` and exits 0 or 1. The reference is written only by
`reproduce --write-reference`, which refuses unless the git tree is clean.
`analyze-sentiment` no longer rewrites its tracked stats file when only timings changed
(NEW-07). The test suite blocks the outside network for itself and for every program
it starts (`tests/conftest.py`, `tests/netguard/`; NEW-09). `requirements.txt` lost
`vaderSentiment`, `textblob`, `nltk`, `yfinance` and the eleven packages only they
needed.

**Updated 25 Nov 2026 by P4 Phase E (PHI-174, the demonstration):** the branch at
`f9b9f3d` was cloned into a new folder outside the repo, a new `.venv` was built from
`requirements.txt`, and `python main.py reproduce` was run there. The fresh
environment's `pip freeze` equals `requirements.txt` (86 lines). The price files'
hashes match. Result: input files identical, classification identical (48 values),
forecaster **within tolerance** (largest difference $0.0000006 against a tolerance of
$0.01), `RESULT: MATCH`, and `git status` clean afterwards. `pytest` in the clone: 233
passed, none skipped, network blocked. The harness baseline is now `.baseline/phi174`.

**A limit found in Phase E: the forecaster varies from run to run in about the seventh
decimal place of a dollar, with TensorFlow's deterministic mode on.** (Corrected on
25 Nov 2026 after chat Claude's review: an earlier version of this paragraph said the
numbers switched once, at 20:05. The run logs show otherwise.) What the run logs
show, read from every `regression-predict` log under `artifacts/runs` in the working
folder (10) and in the clean clone (3):

- **13 runs of seed 42 on 25 Nov, 18:45 to 20:30, gave 3 different results.**

  | Result | Test MAE | Lowest validation loss | Runs | When |
  |---|---|---|---|---|
  | A | 2.64683646540393 | 0.002496883971616626 | 3 | 18:45, 20:04, 20:04 |
  | B | 2.6468366353410757 | 0.002496883738785982 | 3 | 18:49, 19:59, 20:07 |
  | C | 2.64683637184303 | 0.002496883738785982 | 7 | 20:05, 20:18, 20:22, 20:24, 20:26, 20:28, 20:30 |

- **A is the value in the reference log and in `p4-regression-honest.json`.** The
  `regression-ensemble` run at 18:46 trains the same network and also gave A.
- **The largest gap between any two results is $0.00000064** (A against B), over the
  twelve dollar values each log holds (MAE, RMSE and both for each of the five
  forecast days). All twelve differ between every pair. The largest gap in the test
  MAE itself is $0.00000026 (B against C).
- **A differs from B and C in training:** its lowest validation loss is different. **B
  and C have the same lowest validation loss and differ only in the test errors**, so
  as far as the logs show they part after training, when the test set is scored.
- **It follows neither a time nor a commit.** The results are interleaved all
  evening. At commit `f9b9f3d` with a clean tree, 20:05 gave C and 20:07 gave B. At
  `d1737ab` with uncommitted changes, 18:45 gave A and 18:49 gave B. At `98c131d`
  both runs gave A.
- **What is the same in all 13:** the sample counts, the 18 epochs and the epoch the
  weights were kept from, the seed, the input file's hash and the naive forecast.
- All 7 runs made by `reproduce` after the reference log was committed gave C, in the
  working folder and in the clone, with the working `.venv` and with the new one.
  That is why the clone reported "within tolerance" ($0.0000006 from A).
- Three more runs from a dry run of `reproduce` wrote their logs to a temporary folder
  that was deleted; they are not counted here.

The cause is not known and is not part of P4 (PHI-182). Phil's decision of 25 Nov:
run-to-run variation is accepted as a stated limit, and the reference log stays as it
is. Classification is unaffected. The reports give dollars to the cent, so no reported
figure changes. Statements elsewhere that seed 42 "run twice is identical" are true
of the two runs each record made one after the other in one command; they don't mean
every run is identical.

**Updated 26 Nov 2026 by P5 (PHI-175, the honest README):**

- **Phase A, clean-up.** The Alpha Vantage collector (`src/sentiment/collector.py`), its
  `collect-news` verb, the key check and `load_dotenv()` in `main.py`, the collector's
  test, the two key tests, the four old `daily_sentiment_*.csv` files,
  `tools/analyse_sentiment_change.py` and `.env.example` are deleted. The project needs
  no credentials. `docs/analysis/finbert-vs-ensemble.md` stays as a historical record;
  `2793ac7` is the last commit where it could be rebuilt. `requirements.txt` lost
  `imbalanced-learn`, `sklearn-compat`, `mplfinance`, `seaborn` and `python-dotenv`
  (86 lines to 81). In both forecast plots the forecast line now starts on the last day
  of data (2023-12-28) at that day's close; the backtest lines still end on 2023-12-21
  (each test sample's first target day), so the days between are not drawn.
- **Phase B, the fresh clone.** The branch at `7dbb31b` was cloned to a new folder
  outside the repo and a new `.venv` built from `requirements.txt`. `pip freeze` equals `requirements.txt`
  (81 lines); the price files' hashes match; `python main.py reproduce` gave input files
  identical, classification identical (48 values), forecaster **identical** (36 values),
  `RESULT: MATCH`; `pytest` 264 passed; `git status` empty afterwards. Evidence:
  `.baseline/phi175-clone/`.
- **Phase C, the README.** `README.md` is rewritten from scratch (699 lines to 159) and
  leads with the finding. Every result figure in it sits in one of five blocks that
  `tools/readme_results.py` writes from the committed records
  (`p2-results-data.json`, `p4-regression-honest.json`, `p4-regression-as-found.json`,
  `reproduce-reference.json`); `--check` compares without writing, and
  `tests/test_p5_readme.py` fails when a block is stale or the prose carries a result
  figure. The one plot, `docs/images/backtest_and_forecast.png`, is from the clone's
  `reproduce` run at `7dbb31b`.
- **No number moved.** `tools/p2_results.py --compare-with HEAD`: all five runs identical.
  Harness, `.baseline/phi174` against `.baseline/phi175`: 30 identical, the two
  probability files within 2.220e-16, stdout differing only in the run log's timestamp.
  The harness baseline is now `.baseline/phi175`. `pytest`: 309 passed.
- **Rework after review (29 Nov 2026).** The plot's caption now says the dashed line
  tracks the actual price because each forecast starts from the latest known close, and
  that the naive forecast has the lower one-day-ahead error on every seed
  (`docs/analysis/p4-regression.md`, the day 1 columns). The README names who built it.
  `tests/test_p5_readme.py` bans the student ID by its shape and no longer holds it.
  `SEQUENCE_CACHE_DIR` left `src/config/paths.py`: nothing read it. `pytest`: 312
  passed. The final check, a new clone at the rework commit built with exactly the
  README's three commands, is recorded on PHI-175 with its evidence in
  `.baseline/phi175-clone-final/`.
- **Left for P6:** the CV and case-study wording (§7), making the repo public, a licence
  for the code, and the local folder path that two committed P4 records and the audit
  document still hold.

**Updated 8 Dec 2026 by P6 Part 1 (PHI-176, ready to go public):**

- **Redactions, after the fact.** `docs/analysis/p4-regression-honest.json` and
  `p4-regression-as-found.json` had a local folder in one string each (the first with the
  student ID); `docs/audit/AUDIT_2026-07-25.md` had the student ID in the folder name and
  two local paths. Each string now holds a placeholder, and each file says so in a
  `redaction_note` field or a note at the top. No number, hash or other field changed.
- **Headlines reworded (Phil, 8 Dec).** `docs/analysis/finbert-vs-ensemble.md` quoted
  seven news headlines; it now describes each in its own words and says so. Dates,
  scores, publishers and the verdict are unchanged. The quotes, the old paths and the
  student ID stay in git history by Phil's decisions of 6 and 8 Dec.
- **History searched** for secrets and publisher text, every commit on every ref: no
  secret; the seven headlines in `c2cb1b5` and `7dbb31b` and nothing else. The method
  and counts are on PHI-176.
- **Notes about the laptop's own drives** are gone from this file (where clones and the
  FNSPID download sat). The machine's description in §4 stays: it says where results
  were observed.
- **The README** now says `regression-predict` and `regression-ensemble` open a plot
  window and wait for it to close.
- **`.github/workflows/reproduce.yml`** runs the README's three commands from a fresh
  checkout on GitHub's own Windows machine (`windows-latest`, never self-hosted), on a
  manual start and on every push to `main`. A MISMATCH there is reported, not tuned away.
  Its first run, from the P6 branch at `5ae3acb` (8 Dec, Windows Server 2025 image,
  Python 3.12.10): `RESULT: MATCH`, with input files identical, classification identical
  (48 values) and the forecaster within tolerance (largest difference $0.000001); the tree
  was clean afterwards. That run used a temporary trigger for the branch, removed before
  `main` got the file. Run: https://github.com/Twinheaded/sentiment-stock-predictor/actions/runs/48043306687

**Updated 16 Dec 2026 by P6 Part 2 (PHI-176, the site and the claims register):**

- **The repo is public** since 15 Dec 2026 (Phil's own act, after chat Claude's read of
  the history check). An anonymous request gets the repo page (status 200), and the
  GitHub API reports `visibility: public`. The repo's description no longer holds the
  student ID.
- **The CV and the case study were rewritten** from this repo's results, with Phil, in
  four review rounds on 15 and 16 Dec. The CV is a copy of Phil's Word file
  (`Philipus_Sanjaya_CV_2026_P6.docx`, exported to PDF); only the three lines about this
  project changed, and it is the site's `public/resume.pdf` (philsanjaya-dev `4d910d3`).
  The case study is `src/content/projects/market-sentiment.md` at the same commit.
- **§7 is re-run** against the new CV, the new case study and this public repo. Every row
  is Supported. The old rows and what became of each are listed under §7.
- **Found while checking, fixed by PHI-199 (18 Dec 2026):** the README credited the
  whole $0.31 to the leaks, and its limits line misstated what the interval rules out.
  The README's leak sentence, its limits line and the P4 report's opening now agree
  with the case study on the main interpretation. One difference remains, tracked
  separately: the case study credits the whole drop from 737 to 660 training samples
  to the validation set, though 8 of the 77 went to the gaps at the split boundaries.

Everything here was observed on this laptop on 8 Nov 2026 unless marked *estimate* or
dated otherwise. File references are `path:line` at `2b3f24d` unless a line says P2;
P2 moved lines in `main.py` and rewrote `src/features/engineering.py` and
`src/sentiment/analyzer.py`.

---

## 1. Purpose

A COS30018 coursework repo being rebuilt into an honest, reproducible portfolio project.
It holds two independent pipelines behind one CLI:

1. **Classification (the headline).** Does daily news sentiment help predict whether
   Coca-Cola (KO) closes above its open on a trading day? News titles from the FNSPID
   dataset (2010–2023) are scored by FinBERT. A *baseline* random forest trained without
   sentiment features is compared with an *enhanced* one trained with them. (Until P2
   this was IBM on 181 days of Alpha Vantage news.)
2. **Regression.** A GRU/LSTM sequence model forecasts IBM's next 5 closing prices from
   60-day windows, optionally corrected by a SARIMA model fitted to its residuals.
   It uses no sentiment data. Since P3 it is free of test-set leakage and is scored in
   dollars against a naive forecast, which it does not beat.

**Definition of shipped** (project description, proposed 6 Nov):
1. A fresh clone runs end to end with one documented command.
2. No leakage: scalers fit on training data only, a real validation split, and the test
   set untouched until final evaluation.
3. Enough test data for results to mean something, with the sample size reported.
4. The README reports real, reproducible results.
5. Every claim the CV and portfolio site make about the project is true.

Status against that definition (26 Nov 2026): **#1 was demonstrated on this laptop**
(P4, and again in P5 after the clean-up: a clean clone, a new environment,
`python main.py reproduce`, `RESULT: MATCH`), and on 8 Dec 2026 on GitHub's own Windows
machine from a fresh checkout (P6, `RESULT: MATCH`, forecaster within tolerance). **#2 holds since P3**
(`docs/analysis/p3-regression-leakage.md`). **#3 holds for classification** (598 test
days, `docs/analysis/p2-results.md`). **#4 holds since P5, pending Phil's read of the
wording:** the README's figures are written from committed records by
`tools/readme_results.py` and checked by a test. **#5 holds since P6 Part 2 (16 Dec
2026):** the repo is public, and every claim the CV and the case study make about the
project is Supported by this repo (§7).

---

## 2. How to run

All commands run from the repo root in PowerShell or Git Bash.

```bash
py -3.12 -m venv .venv
./.venv/Scripts/python --version          # must print 3.12.10
./.venv/Scripts/python -m pip install --upgrade pip setuptools wheel
./.venv/Scripts/python -m pip install -r requirements.txt
```

```bash
./.venv/Scripts/python -m pytest          # 312 tests since P5; the network is blocked while they run (P4); all pass in a clone
./.venv/Scripts/python tools/readme_results.py --check   # the README's result blocks against the committed records (P5)
./.venv/Scripts/python main.py --help
```

| Verb | What it does | Needs |
|---|---|---|
| `analyze-sentiment` | FinBERT scores every FNSPID title for the ticker → per-article scores (gitignored) and `data/processed/daily_sentiment_<TICKER>.csv` (committed). `--check` scores again and compares instead of writing | the FNSPID slice (`data/raw/fnspid/news/` and `prices/`, gitignored) and FinBERT in the local HF cache (it never downloads) |
| `train-models` | merge FNSPID prices + daily scores, train baseline vs enhanced RF, print metrics | the committed daily score file and `data/raw/fnspid/prices/<TICKER>.csv` (gitignored; rebuild per `data/README.md`) |
| `run-all` | `analyze-sentiment`, then `train-models` | both of the above. Not runnable in a clone: the news slice and the FinBERT model aren't in it (`python main.py --help` says so since P5) |
| `regression-predict` | train GRU, plot backtest + 5-day forecast | the committed `data/raw/fnspid/prices/IBM.csv` (never downloads) |
| `regression-test` | run the `experiments` sweep (one entry) | same |
| `regression-ensemble` | GRU + SARIMA on residuals, plot | same |
| `reproduce` | **The one command (P4).** Runs `train-models` and `regression-predict` as configured and compares their numbers with `docs/analysis/reproduce-reference.json`. Prints `RESULT: MATCH` or `MISMATCH`; exit 0 or 1. `--write-reference` writes the reference instead (clean git tree only) | the committed price files and the committed daily score file. No `MPLBACKEND` needed: it saves plots and opens no window |

The classification verbs take `--ticker NVDA` to use another ticker than the config's.
The four result runs, the exploratory run (P3) and the report come from
`./.venv/Scripts/python tools/p2_results.py`. Add `--compare-with HEAD` to write nothing
and check every committed run's numbers against a fresh run.
The forecaster's five-seed record on the committed IBM file comes from
`./.venv/Scripts/python tools/p4_regression.py --label honest` (P4), and its report from
`./.venv/Scripts/python tools/p4_report.py`, which trains nothing. The as-found record
(the leaky "before") is written by commit `309a8cb`'s own code, unchanged, in a
separate worktree: `tools/p4_as_found.py` (`prepare`, `check`, `run`). P3's records
were measured on the old yfinance cache and stay as they are:
`tools/p3_regression.py` refuses to run, and `tools/p3_report.py` still rebuilds P3's
report from them.

Headless runs: set `MPLBACKEND=Agg`. Since P4 the plots are saved to the run's folder
under `artifacts/runs/` and then shown with `plt.show()`.
`PYTHONUTF8=1` is no longer needed; `main.py:30-34` forces UTF-8 output.

**Caution.** `analyze-sentiment` writes two **tracked** files. The daily score file
comes out byte-identical on this laptop (checked twice per ticker in P2), so it doesn't
dirty `git status`. Since P4 Phase D, `docs/analysis/p2-scoring-stats.json` is left as
it is when nothing but timings would change; each run's timings are in its run log.
`tools/harness.py` itself must be run with `PYTHONUTF8=1`.

**Line endings of the daily score files (P3, 18 Nov 2026).** `.gitattributes` holds one
rule, `data/processed/*.csv -text`, which tells Git never to convert line endings in
those files. Don't remove it.

- *Cause.* Git on this laptop has `core.autocrlf=true`: on checkout it rewrites text
  files with Windows line endings (CRLF). The daily files are written and committed with
  Unix line endings (LF). When P3 switched branches, Git rewrote both in the working
  folder as CRLF (3,522 extra carriage-return bytes each). The data was the same but the
  bytes were not, so the SHA-256 that `tools/p2_results.py` records under `inputs` no
  longer matched the committed `p2-results-data.json`, and `--compare-with` failed on
  that one field for all four runs. `git status` stayed clean throughout, because Git
  compares after converting.
- *Fix.* The rule above, then the two daily files checked out again. They are now LF in
  Git and in the working folder (`git ls-files --eol`: `i/lf w/lf attr/-text`), and their
  SHA-256 equals the committed hashes (KO `a3a50f74…`, NVDA `e59e533a…`). The tool's
  hashing and the committed hashes were not changed.
- *Why this way.* Other code compares these bytes too: `analyze-sentiment --check`
  compares the daily file byte for byte (`src/sentiment/scoring.py`). A clone on any
  machine now gets the same bytes. The price files are gitignored, so Git never touched
  them.

---

## 3. Architecture and data flow

```
configs/config.yaml ──► src/config/loader.py (load_config("classification"|"regression"))
                        src/config/paths.py  (repo-root-anchored data paths)

CLASSIFICATION (since P2, PHI-172)
 data/raw/fnspid/news/<TICKER>.csv (gitignored) ──► src/sentiment/scoring.py: score_ticker
      titles only ──► src/sentiment/analyzer.py: FinBERT, score = P(positive) − P(negative)
                  ──► src/sentiment/daily.py: same-date repeats once; day rule; daily means
                  ──► data/interim/finbert_scores/<TICKER>.csv        (per article, gitignored)
                  ──► data/processed/daily_sentiment_<TICKER>.csv     (per trading day, tracked)
 data/raw/fnspid/prices/<TICKER>.csv ──► src/features/engineering.py: load_and_merge_data
                                 (every trading day 2010-01-04 → 2023-12-28, left join)
                            └──► StockFeatureEngineer.prepare_modeling_data
                                 targets (strict + loose) → prev_* price features → sentiment lags
                                 and interactions → days with news only
                                 → chronological split, nominally 72/8/20 → RobustScaler fit on train only
                            └──► src/models/experiment.py: run_experiment
                                 src/models/classification.py: StockClassifier (RF default)
                            └──► main.py: baseline (18 features) vs enhanced (28) → stdout
                            └──► tools/p2_results.py: 4 runs + 1 exploratory + src/evaluation/comparison.py
                                 (paired interval, verdict rule) → docs/analysis/p2-results.md
 (the Alpha Vantage collector, src/sentiment/collector.py, was deleted in P5)

REGRESSION
 data/raw/fnspid/prices/IBM.csv ──► src/data/prices.py: load_fnspid_prices → repair_price_seam (P4)
                                 ──► src/data/loader.py: load_and_process_data → build_forecaster_data
                                     indicators → src/data/splitting.py: chronological_split
                                     (660 train / 69 validation / 185 test, 4 samples given up at each boundary)
                                     → MinMax scalers fit on the TRAINING rows only → sequences
                                 ──► src/models/regression.py: create_dl_model (Keras Sequential)
                                 ──► src/models/forecaster.py: train_forecaster (seeded; early stopping
                                     watches VALIDATION; takes no test data), evaluate_forecaster
                                     (test MAE/RMSE in dollars + the naive forecast)
                                 ──► main.py handlers: all three verbs go through those two functions
                                 ──► tools/p3_regression.py: five seeds → docs/analysis/p3-regression-*.json
                                     tools/p3_report.py → docs/analysis/p3-regression-leakage.md
                                 ──► src/models/ensemble.py: SARIMA on train residuals
                                 ──► src/evaluation/visualization.py: saved to the run's folder, then plt.show()
                                 ──► src/run_log.py: artifacts/runs/<date>-<time>_<verb>/run.json (P4)
```

- One CLI, seven verbs since P5 (`collect-news` is gone): the `choices` list near the
  end of `main.py`, with `VERB_HELP` above it saying what each verb needs. TensorFlow is imported lazily inside the
  regression handlers, so the classification verbs don't load it.
- One config file with three sections (`common`, `classification`, `regression`).
  `common` is empty since P2: `ticker` and `end_date` moved into each section, because
  classification is KO on 2010-01-04 → 2023-12-28 and regression is IBM on
  2020-01-01 → 2023-12-31. `load_config(namespace, overrides={...})` changes one key
  for one run (the comparison runs and `--ticker` use it).
- Data layout: `data/raw/` (caches and the FNSPID slice), `data/interim/finbert_scores/`
  (per-article scores, gitignored), `data/processed/` (the two daily score files, tracked).
  The four old `data/raw/sentiment_cache/daily_sentiment_*.csv` files were deleted in P5
  (last present at `2793ac7`). The three price files the project reads are committed
  (P4); every other price file is gitignored.
- **Sentiment is FinBERT only** (`src/sentiment/analyzer.py`). VADER, TextBlob, the vendor
  score, the "ensemble" mean and its spread were removed in P2. `vaderSentiment`,
  `textblob` and `nltk` are still in `requirements.txt` but no code imports them.
- **The day rule** (`src/sentiment/daily.py`): an article feeds the first trading day
  strictly after its date, so weekend and holiday articles feed the next open day and
  nothing dated T is used for T.
- **Targets** (`StockFeatureEngineer.add_targets`): strict = T closes above T's open;
  loose = T closes above the previous close. A row with no computable target is dropped,
  never labelled.
- **Features, 28:** 18 price features, all as of the previous close and named `prev_*`
  (`prev_Open`, `prev_High`, `prev_Low`, `prev_Close`, `prev_Volume`, `prev_Return`,
  `prev_SMA_10`, `prev_EMA_20`, `prev_Volatility_10`, `prev_Momentum_5`,
  `prev_Price_SMA_Ratio`, `prev_RSI_14`, and lags 1–3 of `prev_Return` and
  `prev_Volatility_10`), plus 10 sentiment features (`sentiment_score`, `news_count`,
  lags 1–3 of each in trading days, `sentiment_volatility`, `sentiment_volume`).
  A lag on a no-news day is 0 with a count of 0. The baseline is the 18.
- The split takes 20% for test, then 10% of the rest for validation (`test_size: 0.2`,
  `validation_size: 0.1` in `configs/config.yaml`). On KO's 2,991 modelled days that is
  2,154 train / 239 val / 598 test.
- Test and tool code: `tests/` (67 tests: 7 older pipeline tests, 25 for the slice tool,
  35 for the P2 rules in `tests/test_p2_pipeline.py`),
  `tools/harness.py` (M3a behaviour snapshot and compare),
  `tools/readme_results.py` (P5: writes the README's result blocks from the committed
  records; `--check` compares without writing). `tools/analyse_sentiment_change.py`,
  which produced `docs/analysis/finbert-vs-ensemble.md`, was deleted in P5.
- FNSPID tools (P1, PHI-171). They build the slice the classification pipeline reads:
  `tools/fnspid_slice.py` (download, hash check, the one pass over the news file, price
  extraction), `tools/fnspid_coverage.py` (the coverage tables) and their settings in
  `tools/fnspid_slice.yaml`. The slice lives in `data/raw/fnspid/` (gitignored);
  `data/README.md` records its source, licence, hashes and how to rebuild it.
- Snapshots: `.baseline/` (gitignored). M3a's Phase 0 is `run1`/`run2`, its close-out is
  `p5`. This audit added `phi166` (8 Nov 2026, `.venv`). P1 added `phi171`. P2 added
  `phi172`, the first classification baseline on FNSPID data.

---

## 4. Environment

| Item | Value |
|---|---|
| Python | 3.12.10 (`py -3.12`), project-local `.venv`. Stays on 3.12 until shipped (decision 8 Nov; revisit PHI-169). |
| Dependencies | `requirements.txt`, 81 lines since P5 (101 on 8 Nov, 86 after P4), all `==`. Key pins: numpy 2.2.6, pandas 3.0.5, scikit-learn 1.9.0, tensorflow 2.21.0, keras 3.15.0, torch 2.13.0 (CPU build from PyPI), transformers 5.14.1. |
| `.venv` rebuild (8 Nov) | 577 s to install. 2.9 GB apparent size (3.0 GB on disk), 64,438 files. `pip freeze` vs `requirements.txt`: empty diff. |
| GPU | None used. torch is `2.13.0+cpu`. TensorFlow prints "GPU support is not available on native Windows for TensorFlow >= 2.11". |
| FinBERT | `ProsusAI/finbert` in the Hugging Face cache (`~/.cache/huggingface/hub`, 836 MB). Runs fine with `HF_HUB_OFFLINE=1`. |
| Credentials | **None since P5.** No code reads a key or a `.env` file; `.env.example` and `python-dotenv` are gone. `.env` is still gitignored. Until P5 the only one was `ALPHA_VANTAGE_API_KEY` for the collector; that key was revoked in PHI-73. |
| Repo | `Twinheaded/sentiment-stock-predictor`, **public** since 15 Dec 2026 (GitHub API: `visibility: public`). Private until then. |
| Machine | 20 logical CPUs, RTX 4050 6 GB (unused). |

---

## 5. Test and pipeline status (8 Nov 2026)

Every command ran once on `.venv` with `MPLBACKEND=Agg PYTHONUTF8=1`.
`git status --porcelain` was empty after each run.

| Run | Exit | Duration | Result |
|---|---|---|---|
| `pytest` | 0 | 18.3 s (pytest 16.40 s) | `7 passed, 1 warning` (pandas_ta `Pandas4Warning`) |
| `train-models` | 0 | 6.7 s | numbers below; identical to the July audit |
| `collect-news` | 1 | 6.1 s | expected: "ALPHA_VANTAGE_API_KEY is not set", nothing written |
| `run-all` | 1 | 6.1 s | same stop at the key check |
| `analyze-sentiment` (throwaway copy, offline) | 0 | 32.1 s | 618 articles → 181 days. Matches the committed CSV: VADER, TextBlob and vendor columns exact; FinBERT columns within 4.4e-7 |
| `run-all` (throwaway copy, placeholder key, cached API response) | 0 | 31.9 s | full pipeline offline; every metric and importance identical to `train-models` |
| `regression-predict` | 0 | 26.7 s | early stop at epoch 13/50; Keras `input_shape` warning; plot not shown (Agg) |
| `regression-test` | 0 | 20.1 s | one experiment; "validation" (= test set) loss 0.0049, MAE 0.0563, RMSE 0.0698, in MinMax-scaled units |
| `regression-ensemble` | 0 | 27.0 s | stop at epoch 17/50; SARIMA(1,1,1)x(1,1,1,5) seasonal terms insignificant (p 0.50–0.97) |
| `tools/harness.py capture .baseline/phi166` | 0 | 54.1 s | captured |
| `train-models` in a clean `git archive HEAD` export | 0 | 7.2 s | **differs**: downloads live prices; baseline AUC 0.2917 instead of 0.3000 (see NEW-02) |

**Classification result before P2 (IBM, cached Alpha Vantage data; historical, the code
that produced it was replaced on 12 Nov 2026):**

```
stock 250 rows ∩ sentiment 181 rows = 151 merged → 118 clean → 86 train / 9 val / 23 test
Baseline (18 features):  Acc 0.4348  Prec 0.6667  Rec 0.2667  F1 0.3810  AUC 0.3000  (TN 6 FP 2 FN 11 TP 4)
Enhanced (35 features):  Acc 0.4348  Prec 0.5833  Rec 0.4667  F1 0.5185  AUC 0.4333  (TN 3 FP 5 FN 8 TP 7)
Printed verdict: "F1 +0.1376 … significantly IMPROVED" (hard-coded threshold, no test)
Top importances: sentiment_agreement 0.0773, sentiment_score_std 0.0542, ensemble_sentiment_lag_3 0.0531,
                 Volatility_10 0.0516, ensemble_sentiment_std 0.0466, Price_SMA_Ratio 0.0455
```

Both AUCs are below 0.5. On 23 test samples none of these differences is meaningful.

**Harness comparison against the M3a baseline:**

- `compare .baseline/p5 .baseline/phi166` (M3a close-out → today): **27 identical**,
  including `clf_metrics.json`, all predictions, splits, importances and the byte-for-byte
  `train-models` stdout. 2 differ: `clf_baseline_proba.npy` (max |Δ| 2.220e-16) and
  `clf_enhanced_proba.npy` (1.110e-16), both inside M3a's ≤1e-15 band. 2 are noisy by
  design (`timings.json`, regression stdout).
- `compare .baseline/run1 .baseline/phi166` (M3a Phase 0 → today): 24 identical, the same
  picture M3a closed on (path lines, CSV read paths and `resolution.json` differ by design).

**Verdict:** the rebuilt `.venv` reproduces M3a exactly. Nothing has drifted since August.

### P2 status (12 Nov 2026, PHI-172)

| Run | Result |
|---|---|
| `pytest` | `67 passed, 2 warnings in 15.06s` |
| `main.py analyze-sentiment` (KO) | 10,521 titles (9,648 distinct) scored in 157 s; 3,521 trading days written, 2,995 with news |
| `main.py analyze-sentiment --ticker NVDA` | 11,862 titles (10,923 distinct) in 178 s; 1,737 days with news |
| `analyze-sentiment --check` (both tickers) | second run identical to the first for both: largest score difference 0.0 over 22,383 titles, daily files byte-identical |
| `main.py train-models` | exit 0; KO, 2,154 / 239 / 598 |
| `tools/p2_results.py` | four runs, all "no measurable effect" |
| `tools/harness.py capture .baseline/phi172` | captured (run with `PYTHONUTF8=1`) |
| `compare .baseline/phi171 .baseline/phi172` | all 6 regression data artifacts and both exit codes identical; every classification artifact differs, as intended |

**Classification result (KO, FNSPID, strict target, all tagged titles: the pre-declared headline):**

```
3,521 trading days → 3,507 with price features → 2,991 with news → 2,154 train / 239 val / 598 test
Test window 2021-06-02 → 2023-12-18; up days 49.3%; always guessing "down" scores 50.7%
Baseline (18 features):  Acc 0.4883  Prec 0.4703  Rec 0.2949  F1 0.3625  AUC 0.4679  (TN 205 FP 98 FN 208 TP 87)
Enhanced (28 features):  Acc 0.5084  Prec 0.5020  Rec 0.4271  F1 0.4615  AUC 0.5104  (TN 178 FP 125 FN 169 TP 126)
Accuracy difference +2.0 points, 95% interval −1.8 to +6.0 (10,000 paired resamples, seed 42)
Verdict by the PHI-172 rule: no measurable effect
```

| Run | Test days | Majority guess | Baseline | Enhanced | Difference (95% interval) |
|---|---|---|---|---|---|
| Headline (KO, strict, all titles) | 598 | 50.7% | 48.8% | 50.8% | +2.0 (−1.8 to +6.0) |
| Loose target | 598 | 53.0% | 48.5% | 48.0% | −0.5 (−4.3 to +3.5) |
| Company-naming titles | 399 | 51.1% | 48.6% | 51.6% | +3.0 (−2.0 to +7.8) |
| NVDA | 347 | 54.5% | 47.3% | 50.7% | +3.5 (−2.3 to +9.2) |

The price-only baseline is below the majority guess in all four runs. Until P3,
`train-models` printed "significantly IMPROVED" for the headline (AUD-019); since P3
Phase A it prints the interval and the rule's verdict.

### P3 Phase A status (18 Nov 2026, PHI-173)

| Run | Result |
|---|---|
| `pytest` | `83 passed, 2 warnings in 22.31s` (16 new tests in `tests/test_p3_classification.py`) |
| `tools/p2_results.py --compare-with HEAD` | exit 0; all four committed runs identical in 18 fields each (every number, date, input hash and feature importance) |
| `tools/p2_results.py` | report regenerated: the price-range limit (§8 of the report) and the exploratory run (§5 of the report) added |
| `tools/harness.py capture .baseline/phi173a` | captured (run with `PYTHONUTF8=1`) |
| `compare .baseline/phi172 .baseline/phi173a` | 28 identical, including `clf_metrics.json`, all predictions, splits, confusion matrices, importances and all 6 regression data artifacts. `train-models` stdout differs, as intended. Both `proba` files differ by at most 2.220e-16, inside M3a's ≤1e-15 band. 2 noisy by design (`timings.json`, regression stdout) |

**What `train-models` prints now** (headline config):

```
Difference:               +2.0 points (95% interval -1.8 to +6.0; 10,000 paired resamples of test days, seed 42)
Rule: "sentiment helps" only if that interval excludes zero AND the enhanced model beats the majority guess.
Verdict: no measurable effect
```

**The price-range limit** (computed by the report tool for each run). The models' inputs
include dollar-level prices, and the test window sits largely above the training range:

| Run | Close in training | Close in test | Test days above the training maximum |
|---|---|---|---|
| KO (headline, loose target, exploratory) | 25.01 to 60.13 | 52.30 to 66.21 | 312 of 598 (52.2%) |
| KO, company-naming titles | 25.01 to 60.13 | 52.30 to 66.21 | 232 of 399 (58.1%) |
| NVDA | 2.85 to 333.76 | 112.27 to 504.09 | 143 of 347 (41.2%) |

**The exploratory run** (declared on PHI-173 after the headline was seen; it can't change
the headline or its verdict). Headline settings with six dollar-level features removed
from both models (`exclude_features` in the config, empty by default), leaving 12
baseline and 22 enhanced features: majority guess 50.7%, baseline 50.8%, enhanced 51.5%,
difference +0.7 points (95% interval −3.5 to +5.0). The interval includes zero: no lead.

### P3 Phase B status (18 Nov 2026, PHI-173): the forecaster as found

Both AUD-004 leaks are still in place here. These numbers are the "before".

| Run | Result |
|---|---|
| `pytest` | `96 passed` (13 new tests in `tests/test_p3_regression.py`) |
| `tools/p3_regression.py --label as-found` | exit 0, 90 s; wrote `docs/analysis/p3-regression-as-found.json` |
| `main.py regression-predict` / `regression-test` / `regression-ensemble` | exit 0 each; no `input_shape` warning; no download |
| `compare .baseline/phi173a .baseline/phi173b` | all 6 regression data artifacts identical (the loader is untouched); classification artifacts identical apart from the `proba` rounding noted above |

Data: IBM, 1,006 price rows → 987 after the indicator warm-up → 923 samples (60 days in,
5 days out) → 738 train / 185 test, no validation set. Test targets run 2023-03-31 to
2023-12-29. Close in the training rows: 71.11 to 135.70; 300 of the 925 test targets
(32.4%) sit above the training maximum.

Test error in dollars over all 5 forecast days (GRU as configured):

| Seed | MAE | RMSE | Epochs run |
|---|---|---|---|
| 42 | 2.16 | 2.71 | 14 |
| 43 | 2.49 | 3.08 | 12 |
| 44 | 2.52 | 3.23 | 10 |
| 45 | 2.60 | 3.17 | 10 |
| 46 | 2.06 | 2.60 | 16 |
| **Mean** | **2.37** | | |
| Naive forecast (each day = the last known close) | 1.80 | 2.31 | |

The forecaster's error is above the naive forecast's on all five seeds, even with both
leaks helping it. Repeatability: seed 42 run twice in one command gives identical
predictions, and `main.py regression-predict` in a separate process gives the same
$2.16. (P4 later found that separate runs can differ in about the seventh decimal
place: see "A limit found in Phase E" at the top.)

### P3 Phase C status (24 Nov 2026, PHI-173): the leaks fixed

| Run | Result |
|---|---|
| `pytest` | `151 passed` (55 new test cases in `tests/test_p3_leakage.py`) |
| `tools/p3_regression.py --label honest` | exit 0; wrote `docs/analysis/p3-regression-honest.json`; the tool confirmed the test samples are the same 185 as the as-found record |
| `main.py regression-predict` / `regression-test` / `regression-ensemble` | exit 0 each; no `input_shape` warning; no download |
| `tools/p2_results.py --compare-with HEAD` | all five committed classification runs identical |
| `compare .baseline/phi172 .baseline/phi173c` | every classification artifact identical apart from the `train-models` stdout and the two `proba` files (2.220e-16, inside the accepted 1e-15 band). `reg_test_dates.npy` identical. The other regression data artifacts differ, as intended |

**The split.** One function, `chronological_split` in `src/data/splitting.py`, serves both
pipelines. It is told which side gets the odd sample when the test fraction doesn't
divide the samples evenly (`split_leftover` in the config, no default). Classification
says `train` and keeps KO at 2,154 / 239 / 598. The forecaster says `test` and keeps the
same 185 test samples that were fixed before any P3 number existed. The two pipelines
rounded differently before they shared a splitter; both rules were kept so that neither
test set changed after results had been seen (Phil, 24 Nov).

**The forecaster's data, honest:** 923 samples → 661 train / 69 validation / 185 test.
8 samples are given up to the two gaps (4 at each boundary: forecast days minus 1).
Scalers are fit on the first 725 rows (to the last training sample's last target day).

Test error in dollars, same five seeds, same 185 test samples:

| Seed | As found: MAE | Honest: MAE | As found: RMSE | Honest: RMSE |
|---|---|---|---|---|
| 42 | 2.16 | 2.74 | 2.71 | 3.39 |
| 43 | 2.49 | 2.90 | 3.08 | 3.59 |
| 44 | 2.52 | 2.70 | 3.23 | 3.28 |
| 45 | 2.60 | 2.75 | 3.17 | 3.45 |
| 46 | 2.06 | 2.58 | 2.60 | 3.22 |
| **Mean** | **2.37** | **2.73** | **2.96** | **3.39** |
| Naive forecast | 1.80 | 1.80 | 2.31 | 2.31 |

The honest forecaster does not beat the naive forecast on any of the five seeds.

### P3 Phase D status (24 Nov 2026, PHI-173): results

| Run | Result |
|---|---|
| `tools/p3_report.py` | wrote `docs/analysis/p3-regression-leakage.md` from the two records; it stops if their test samples, seeds or price file differ |
| `pytest` | `151 passed` |
| `tools/harness.py capture .baseline/phi173` | captured (run with `PYTHONUTF8=1`); now also saves the forecaster's validation arrays |
| `compare .baseline/phi172 .baseline/phi173` | 23 identical: every classification artifact except the `train-models` stdout and the two `proba` files (largest difference 3.331e-16, inside the accepted 1e-15 band), both exit codes, and `reg_test_dates.npy`. The forecaster's training and test arrays and scaler numbers differ, as intended; 2 files are new (`reg_X_val.npy`, `reg_y_val.npy`); 2 are noisy by design |

**The claim, by the rule pre-declared on PHI-173:** the honest forecaster does not beat the
naive forecast. Its test MAE is below the naive forecast's $1.80 on 0 of 5 seeds (mean
$2.73, range $2.58 to $2.90). The leaks made the error look $0.37 smaller, 13% of the
honest error.

**Limits worth carrying forward:** one ticker and one nine-month test window; overlapping
test samples and no interval; the fix changes the scaler, the validation data, the gaps
and the training-set size together, so the $0.37 isn't split between them; 32.4% of test
targets sit above the training rows' highest close; the ensemble's SARIMA part is never
scored on the test set.

---

## 6. July audit findings: status

Fixed = the defect is gone. Open = still present. Obsolete = the code it lived in no longer exists.

| ID | Sev | Status | Evidence (8 Nov 2026) |
|---|---|---|---|
| AUD-001 plaintext API keys | High | **Fixed** | `api_keys.py` absent; `git log --all -- api_keys.py` empty (never committed); key read from env at `main.py:77`; provider revocation confirmed by Phil on PHI-73 (2 Aug) |
| AUD-002 fabricated README results | High | **Fixed** (P5) | The README was rewritten from scratch. Every result figure in it sits in a block that `tools/readme_results.py` writes from a committed record in `docs/analysis/`, and `tests/test_p5_readme.py` fails if a block is stale, if the prose carries a result figure, or if any of the old figures is present. *As found (8 Nov):* `README.md:486-500` showed Acc 0.5234/0.5678; `:530-531` MAE ~$2.34, RMSE ~$3.67; that day's run gave Acc 0.4348 both |
| AUD-003 Windows Unicode crash | High | **Fixed** | `main.py:30-34` reconfigures stdout/stderr; `test_entrypoint_survives_piped_output` passed with `PYTHONUTF8` removed |
| AUD-004 regression leakage | High | **Fixed** (P3 Phase C) | Was: scaler fit on the full series; test set passed as validation data by all three verbs. Now: `build_forecaster_data` in `src/data/loader.py` fits every scaler on the training rows only, and `train_forecaster` in `src/models/forecaster.py` takes training and validation data and no test data. A third, smaller leak is also closed: neighbouring parts shared target days, so each earlier part gives up 4 samples. Shown by `test_changing_test_period_prices_changes_nothing_before_it` and `test_no_earlier_part_shares_a_target_day_with_a_later_part` in `tests/test_p3_leakage.py` |
| AUD-005 pytest collection error | High | **Fixed** | `pytest` → 7 collected, 7 passed |
| AUD-006 toothless sentiment tests | Med | **Fixed**, then **obsolete** (P5) | `tests/test_sentiment_collector.py:13-23` bare asserts; no `PytestReturnNotNoneWarning` in today's run. P5 deleted that test file with the collector it tested |
| AUD-007 pandas 3 `fillna` no-ops | Med | **Obsolete** | host functions deleted in M3a (`2442804`); `grep fillna` over `src/ main.py tools/ tests/` → one comment only (`main.py:56`) |
| AUD-008 README regression invocation | Med | **Fixed** (P5) | The README's command table lists the verbs of `main.py` as they are (`regression-predict`, `regression-test`, `regression-ensemble`), and the same test fails if `regression_main` appears in it. *As found (8 Nov):* `README.md:315-317` said `python regression_main.py predict` |
| AUD-009 dead code | Med | **Fixed** | grep for all 10 deleted symbols and the Finnhub/NewsAPI clients → no matches |
| AUD-010 two divergent configs | Med | **Fixed** | one `configs/config.yaml` + loader; date split documented as deliberate at `configs/config.yaml:33-41` |
| AUD-011 unpinned deps, dead `venv/` | Med | **Fixed** | 101/101 lines pinned `==`; freeze diff empty; no `venv/` or `phil_venv/` on disk |
| AUD-012 missing key template | Med | **Fixed**, then **obsolete** (P5) | replaced by `.env.example`; `main.py:79-83` pointed to it. P5 deleted `.env.example` and the key check: no code reads a key |
| AUD-013 unused key imports | Med | **Fixed** | `grep "FINNHUB\|NEWSAPI" main.py` → none |
| AUD-014 `cm.ravel()` assumes 2×2 | Low | **Fixed** (P3 Phase A) | `StockClassifier.evaluate` in `src/models/classification.py`: `confusion_matrix(..., labels=[0, 1])` keeps the matrix 2×2, and AUC is reported as undefined (NaN) when the truth holds one class, never as 0.5. Before: `IndexError: index 1 is out of bounds for axis 1 with size 1`. After: `test_evaluate_survives_one_class_truth_and_predictions` and two sibling tests pass |
| AUD-015 XGBoost early stopping not set | Low | **Open** | `src/models/classification.py:161-167` passes `eval_set` but no `early_stopping_rounds` anywhere (path unused by config) |
| AUD-016 RF params splatted into every model | Low | **Fixed** (P3 Phase A) | `model_params` in `configs/config.yaml` is now one block per model type, and `model_params_for` in `src/models/experiment.py` hands a model only its own block. The random forest's three settings are unchanged. Before, `model_type="logistic"` → `TypeError: LogisticRegression.__init__() got an unexpected keyword argument 'n_estimators'`. After: `test_every_supported_model_type_works_from_the_config` passes for all three types, on made-up data only |
| AUD-017 forecast dates on weekends | Low | **Fixed** (P4 Phase C) | `next_weekdays` in `src/evaluation/visualization.py`: the forecast is drawn on the next weekdays after the last day of data (2023-12-29, then 2024-01-01 to 04). Market holidays aren't known to it, so a weekday holiday is still used. *As found:* `timedelta(days=x)` put forecasts on Saturdays and Sundays. `tests/test_p4_runlog.py` |
| AUD-018 blanket warning suppression | Low | **Fixed** | no `filterwarnings` call left; explanation at `main.py:54-58` |
| AUD-019 "significantly IMPROVED" | Low | **Fixed** (P3 Phase A) | `train-models` prints the paired interval and the verdict from PHI-172's rule (`src/evaluation/comparison.py`); no threshold is left in `main.py`. The interval's settings live in `configs/config.yaml` (`interval_level`, `interval_resamples`, `interval_seed`), read by both `train-models` and `tools/p2_results.py`. Before: `✓ Conclusion: Sentiment features significantly IMPROVED performance.` After: `Verdict: no measurable effect` (§5) |
| AUD-020 duplicate price cache | Low | **Fixed** | `find` → one `IBM_2020-01-01_2023-12-31.csv`, under `data/raw/data_cache/` |
| AUD-021 Alpha Vantage truncation | Med | **Superseded by P2** (the pipeline no longer reads this data; KO now has 598 test days) | daily rows/coverage: IBM-2023 181 (2023-05-17→12-31), IBM-2024 248, KO-"2018–2023" 83 (2023-10-09→12-31), KO-2023–2024 155 (2024-07-23→12-31) |
| AUD-022 Keras `input_shape` | Low | **Fixed** (P3 Phase B) | `create_dl_model` in `src/models/regression.py` declares the shape with an `Input` object. Before: `UserWarning: Do not pass an input_shape/input_dim argument to a layer…`. After: `test_building_the_model_raises_no_input_shape_warning` passes for LSTM, GRU and RNN, and the three regression verbs print no such warning |

Totals on 8 Nov: 11 fixed, 1 obsolete, 10 open. **After P2: 11 fixed, 1 obsolete,
1 superseded (AUD-021), 9 open** (AUD-002, 004, 008, 014, 015, 016, 017, 019, 022).
**After P5: 1 open, AUD-015** (XGBoost early stopping, on a path the config doesn't use;
left open on purpose). P3 closed 004, 014, 016, 019 and 022; P4 closed 017; P5 closed 002
and 008.

### New findings from this refresh

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| NEW-01 | Med | **Fixed in P2** (targets are computed for day T from T's own prices; a row with no target is dropped; `tests/test_p2_pipeline.py`). *As found:* **The last row gets a made-up label.** Its next close is NaN, `NaN > 0` is False, so it's labelled "down" and kept. It is the last of the 23 test samples. | `src/features/engineering.py:116-121`; probe: 2023-12-29, `future_close` NaN, `target` 0; `y_test[-1] = 0` |
| NEW-02 | High | **Half closed by P4 Phase A.** The FNSPID price files for KO, NVDA and IBM are committed byte for byte (`tests/test_p4_data.py` checks their hashes), so a clone can run classification with no download. **Closed by P4 Phase B:** regression reads the committed IBM file too, and no code downloads prices. *After P2:* classification no longer used yfinance, but FNSPID prices were gitignored, so a clone had to rebuild them (a 590 MB download). *As found:* **A fresh clone can't reproduce the numbers.** Price caches are gitignored, so a clone downloads from yfinance, which now returns dividend-adjusted prices ~2.5% lower than the 2025 cache (volume identical). Baseline AUC becomes 0.2917 instead of 0.3000. | `.gitignore:27-28`; clean-export run; max relative price difference 0.0253. Breaks shipped #1 and M3a's "clone and run to identical numbers" |
| NEW-03 | Low | **Fixed in P2** (every trading day is kept; lags and indicators count trading days; weekend and holiday articles feed the next trading day). *As found:* The inner join skips days. Indicators and lags are computed over joined rows, not trading days, and 6 of 150 "next-day" targets span 2 trading days. 30 of 181 sentiment days (weekends/holidays) are dropped, not rolled forward. | `src/features/engineering.py:79-85,140-145`; gap counts {1: 144, 2: 6} |
| NEW-04 | Med | **Fixed by P4 Phase C:** every number-producing verb writes a run log and the plots are saved (`src/run_log.py`, `artifacts/runs/`). *As found:* No run is logged and no plot is saved. Metrics go to stdout only; plots call `plt.show()` with no `savefig`. There is nothing on disk for the README to cite. | `src/evaluation/visualization.py:77,172`; no writes under `artifacts/` |
| NEW-05 | Med | Regression reports only MinMax-scaled metrics, and `regression-test` labels test-set metrics as "validation". No dollar-scale test metric exists. **Half fixed by P3 Phase B:** all three verbs now print test MAE and RMSE in dollars next to the naive forecast's (`src/models/forecaster.py`, `src/evaluation/regression_metrics.py`). **Fixed by P3 Phase C:** the "validation" numbers in `regression-test` now come from the validation set, and the test set is scored separately in dollars. | `run_regression_test` in `main.py` |
| NEW-06 | Low | TensorFlow training was unseeded. Early stopping landed on epoch 13 on 8 Nov (July: 17; M3a: 20 vs 10). **Fixed by P3 Phase B:** `set_seed` in `src/models/forecaster.py` seeds Python, NumPy and TensorFlow from `regression.seed` and switches on TensorFlow's deterministic ops. Seed 42 run twice in one command gives identical predictions (largest difference $0.000000). **Limit found in P4 Phase E:** separate runs of the same seed are not always identical. 13 `regression-predict` runs on 25 Nov gave 3 results, at most $0.00000064 apart, with deterministic ops on (see "A limit found in Phase E" at the top; cause: PHI-182). | `docs/analysis/p3-regression-as-found.json`, `repeat_check` |
| NEW-07 | Low | **Fixed by P4 Phase D:** `merge_scoring_stats` in `main.py` leaves the stats file alone when only timings differ (`tests/test_p4_reproduce.py`). **Changed by P2.** The daily file is rewritten byte-identically; `docs/analysis/p2-scoring-stats.json` (timings) is what dirties the repo now. *As found:* `analyze-sentiment` overwrites a tracked file, so following the docs dirties the repo. | `src/config/loader.py:84-85` + `.gitignore:40` |
| NEW-08 | Low | **Obsolete after P2** (the collector was unused; P5 deleted it). *As found:* `relevance_score` is collected and never used; 57.6% of IBM-2023 articles score below 0.10 relevance. | `src/sentiment/collector.py:139`; `docs/analysis/finbert-vs-ensemble.md` |
| NEW-09 | Low | **Fixed by P4 Phases B and D:** `test_data_processor` reads the committed IBM file, and the suite blocks the outside network for itself and for the programs it starts (`tests/conftest.py`, `tests/netguard/sitecustomize.py`); a test that opens a connection fails. *As found:* `test_data_processor` needs live internet (yfinance), so the suite fails offline. Since P2, `test_entrypoint_survives_piped_output` also needs the local FNSPID price file, and one FinBERT test skips when the model isn't cached. | `tests/test_data_processor.py:18-25` |
| NEW-10 | Info | **Fixed 15 Dec 2026:** Phil made the repo public (P6). *As found:* the repo was private, but the CV called it a "public portfolio project". | GitHub API: `visibility: public` |
| NEW-11 | Info | **Partly closed:** `set_seed()` exists since P3 and run logs since P4 Phase C; there is still no `DECISIONS_LOG.md`. *As found:* Global rules not yet applied here: no run log (git SHA, data hash, seed), no `set_seed()`, no `DECISIONS_LOG.md`. (`data/README.md` was added by P1, 11 Nov.) | file listing |

---

## 7. Claims register

**Re-run 16 Dec 2026 (P6 Part 2, PHI-176).** Sources:
- **CV:** philsanjaya-dev `public/resume.pdf` at `4d910d3`, which is
  `Philipus_Sanjaya_CV_2026_P6.pdf` (SHA-256 `891cb085…`), the lines about this project.
- **Case study:** philsanjaya-dev `src/content/projects/market-sentiment.md` at `4d910d3`:
  frontmatter, metric cards and body.
- **This repo:** public, at `39df0f6`.

**Supported** = this repo shows it, or, where a row says so, Phil confirmed it (personal
facts this repo can't show). Every row is Supported. The registers of 8 Nov to 8 Dec are
in git history (`39df0f6:PROJECT_CONTEXT.md`); what became of each old row is listed at
the end of this section.

### CV

| # | Claim | Status | Evidence |
|---|---|---|---|
| C1 | "Coursework rebuilt into a public portfolio project" | Supported | public since 15 Dec 2026 (§4, NEW-10); rebuilt Aug–Nov 2026 (README intro) |
| C2 | Stack: Python, TensorFlow/Keras, FinBERT (Hugging Face), scikit-learn, pytest, GitHub | Supported | `requirements.txt`; `src/sentiment/analyzer.py` (FinBERT); `tests/`; the repo is on GitHub |
| C3 | "Led an AI-assisted audit of a stock prediction project, identifying data leakage, unreproducible results and a test set limited to 23 samples" | Supported | `docs/audit/AUDIT_2026-07-25.md`: auditor Claude Code; AUD-004 (leakage), AUD-002 (README results not what the code printed); 23 test samples. README, "What the 2025 version got wrong" (the 2025 headline can't be reproduced). Phil directed it (README, "How it was built") |
| C4 | "Directed the Python refactoring, consolidating configuration and restoring automated tests while preserving deterministic outputs" | Supported | `54d1b7b`, `0a9714c` (one YAML config); `47033ec` (`pytest` from 0 tests run to 7 passed, AUD-005); the M3a harness compared deterministic outputs with a pre-refactor snapshot (§5: 27 identical, the probability files within 1e-15, 2 noisy by design) |
| C5 | "Redesigned experiments using FNSPID data and evaluated sentiment across 598 trading days, finding no statistically significant improvement in prediction accuracy" | Supported | `docs/analysis/p2-results-data.json`, headline run: 598 test days, +2.0 points, 95% interval −1.8 to +6.0 (includes zero, so not significant at 95%); README Results |
| C6 | Summary: ML pipelines "built and audited … with a focus on reproducibility and honest evaluation" | Supported | the audit (`docs/audit/`); one command reproduces the headline results (`main.py reproduce`; MATCH on the laptop and in GitHub runs 48043306687 and 48048609895); the README's figures are written from committed records. Limits: two Windows machines only; the forecaster repeats within a $0.01 tolerance, not bit for bit (PHI-182) |

### Case study

| # | Claim | Status | Evidence |
|---|---|---|---|
| S1 | Card: direction accuracy without → with sentiment, 48.8% → 50.8% (KO, 598 test days) | Supported | `p2-results-data.json` run 0: 0.4883 → 0.5084, 598 test days |
| S2 | Card: difference +2.0 pts, 95% interval −1.8 to +6.0, 10,000 paired resamples, includes zero | Supported | README Results; `p2-results-data.json` |
| S3 | Card: always guessing "down" 50.7% | Supported | `p2-results-data.json` run 0: `majority_direction` down, 0.5067 |
| S4 | Card: forecast MAE $2.66 vs $1.96 (IBM, 5 seeds, 185 test samples) | Supported | `docs/analysis/p4-regression-honest.json`; README Results |
| S5 | Card: the GRU beats the naive forecast on 0 of 5 seeds; the rule needed 5 of 5 | Supported | README Results and "The finding" |
| S6 | Card: MAE gap $0.31, original $2.35 vs corrected $2.66, same seeds; combines both leak fixes with a validation split (660 training samples, not 737) | Supported | `docs/analysis/p4-regression.md`: lines 35–36 (737/0 against 660/69) and 152 ("the effect of all of them together") |
| S7 | Summary: revisiting the project showed how data leakage and limited test data had affected the results | Supported | AUD-004 (leakage); the 23-sample test set (audit; README) |
| S8 | Stack: Python, FinBERT, scikit-learn, TensorFlow/Keras, pytest; period 2025–2026; link to this repo | Supported | `requirements.txt`; README intro (2025 coursework, rebuilt 2026); the repo is public |
| S9 | Built in 2025 for COS30018 Intelligent Systems at Swinburne University of Technology | Supported | `main.py:2` and the audit (COS30018); the audit doc's folder name (Intelligent Systems); Swinburne confirmed by Phil, 16 Dec 2026 |
| S10 | The submitted report showed F1 rising from 0.22 to 0.57 | Supported | README, "What the 2025 version got wrong" |
| S11 | After the assignment Phil was still curious about what news adds beyond prices, and went back in July 2026 | Supported (Phil) | Phil's own account, confirmed 16 Dec 2026; the audit is dated 25 Jul 2026 |
| S12 | The audit, run with Claude Code: README results not what the code printed; two forecaster leaks; 23 test samples because the news API returned only recent articles; the F1 improvement not reproducible | Supported | audit: auditor line, AUD-002, AUD-004; README "What the 2025 version got wrong" |
| S13 | Rebuilt Aug–Nov 2026; direction now on 14 years of daily news and prices; forecaster scaling and early stopping use only training and validation data; success criteria written before any results | Supported | README intro and "The finding"; classification 2010-01-04 → 2023-12-28 (§3); P3 (`src/data/splitting.py`, `src/models/forecaster.py`) |
| S14 | FNSPID (Dong, Fan and Peng, 2024), CC BY-NC 4.0; KO 2010–2023 gives 598 test days | Supported | README "The data"; `data/raw/FNSPID_PRICES.md`; §3 |
| S15 | FinBERT scores each headline; a headline counts towards the next trading day, never its own | Supported | `src/sentiment/analyzer.py`; `src/sentiment/daily.py` (the day rule, §3) |
| S16 | The same random forest on 18 price features, then plus 10 sentiment features; the two success rules | Supported | §3 (features); README "The finding" (both rules) |
| S17 | One CLI and one YAML config; split 2,154 / 239 / 598; scaler fitted on training rows only | Supported | `main.py`; `configs/config.yaml`; §3; `src/features/engineering.py` (`scale_features`) |
| S18 | GRU, two layers of 128, 60-day windows of IBM prices and indicators, next five closes, optional SARIMA on residuals; scalers on training rows; early stopping on a validation set; test scored once | Supported | `configs/config.yaml` (`n_layers: 2`, `layer_size: 128`, `layer_type: GRU`, `n_steps: 60`, `lookup_step: 5`); `src/models/ensemble.py`; `src/models/forecaster.py` |
| S19 | During the refactor, deterministic outputs were checked against a pre-refactor snapshot | Supported | `tools/harness.py`; §5 (M3a and later comparisons) |
| S20 | `reproduce` reruns the headline direction run and the forecaster at its one configured seed, not the comparisons or the five seeds; direction exact, forecaster within $0.01 because training runs aren't bit-identical | Supported | README "Reproduce it with one command"; `src/reproduce.py`; `regression.reproduce_tolerance_dollars`; PHI-182 |
| S21 | A GitHub-hosted Windows runner runs it on every push to `main`; its first two runs, 8 Dec 2026, both reported a match | Supported | `.github/workflows/reproduce.yml` (`windows-latest`); runs 48043306687 and 48048609895, both `RESULT: MATCH` (the complete run history on 16 Dec) |
| S22 | Results: 292 / 304 / 303 correct of 598; three comparison runs reach the same conclusion; not comparable with the 2025 F1 | Supported | `p2-results-data.json` confusion matrices (baseline TN 205 + TP 87; enhanced TN 178 + TP 126; down days TN + FP = 303); README table |
| S23 | The price-only baseline scored below the majority guess in the headline run and all three comparisons | Supported | `p2-results-data.json` runs 0–3 (0.488 < 0.507, 0.485 < 0.530, 0.486 < 0.511, 0.473 < 0.545); README Limits |
| S24 | Reflection: together the original setup's choices made the error look about 12% lower; 304 vs 303; the naive forecast beat the GRU on every seed | Supported | $0.31 / $2.66 = 11.7% (`p4-regression.md`); S22; README Results (0 of 5) |
| S25 | Next experiment: sentiment into the five-day forecaster, not yet done | Supported | README "How it was built, and what's next"; the regression pipeline reads no sentiment (§1) |
| S26 | Development note: Claude Code ran the audit and wrote the rebuild's code under Phil's direction; Phil set the scope, made the data and design decisions, and approved each milestone after review | Supported (Phil) | audit auditor line; README "How it was built"; Phil's role confirmed by Phil, 16 Dec 2026 |

### What became of the old rows

| Old row (8 Nov to 8 Dec) | Old status | Now |
|---|---|---|
| C1 "public portfolio project" | Contradicted | same wording, now true: C1 |
| C2 stack | Supported | unchanged: C2 |
| C3 audit findings (credentials, "fabricated" results, leakage, ~23 samples) | Supported | reworded by Phil as an AI-assisted audit: C3 |
| C4 "removed ~40% dead code" | Contradicted (overstated) | removed; the refactor line is now C4 |
| C5 src/ layout, one YAML config, one CLI | Supported | folded into C4 (configuration) |
| C6 "repaired the test suite" | Supported | folded into C4 (automated tests) |
| C7 deterministic artifacts bit-identical | Supported | folded into C4 (deterministic outputs) |
| C8 F1 0.22 → 0.57 on 35 features | Contradicted | removed from the CV; C5 states the measured result |
| C9 "leakage fix and FNSPID migration in progress" | Out of date | removed; C5 |
| C10 summary | Supported since P5 | unchanged: C6 |
| S1 F1 0.2222 → 0.5714 | Contradicted | removed as a result; kept only as the 2025 report's claim (S10) |
| S2 accuracy 39.1% → 47.8% | Contradicted | replaced by S1 |
| S3 ROC AUC 0.3917, +0.000 | Contradicted | removed |
| S4 35 vs 18 features | Now outdated | replaced by S16 (18, plus 10) |
| S5 the 35-feature breakdown | Now outdated | removed |
| S6 667 days of sentiment | Now outdated | removed |
| S7 86 train / 23 test | Now outdated | replaced by S17; 23 kept as the audit's finding (S12) |
| S8 confusion matrix TN 3, FP 5, FN 7, TP 8 | Contradicted | replaced by S22 |
| S9 sentiment in five of the top six importances | Contradicted | removed |
| S10 VADER, TextBlob, FinBERT and the feed's score | Now outdated | replaced by S15 (FinBERT only) |
| S11 Finnhub and NewsAPI clients never wired | Now outdated | removed |
| S12 fetches cached to CSV | Now outdated | removed |
| S13 two pipelines separated, 630+/1,330− | Now outdated | removed; S17 (one CLI) |
| S14 logistic, RF, XGBoost behind one class | Supported, with caveats | removed (only the random forest is described) |
| S15 chronological splits, scaler on training only | Supported | kept: S17 |
| S16 GRU 2 × 128, 60-day windows, 5-day forecast | Supported | kept: S18 |
| S17 SARIMA on training residuals | Supported | kept: S18 |
| S18 early stopping monitored the test set (disclosed) | Supported historically | now told as one of the two leaks, fixed: S12, S13, S18 |
| S19 "sklearn-style interface" trains with `train()` | Supported | removed |
| S20 "Fewer API calls after refactor": pending | Not yet | removed (the collector it described was deleted in P5) |
| PHI-166 review, unlisted: three interaction terms | true on 8 Nov | removed (P2 left two, and the case study no longer lists features) |
| PHI-166 review, unlisted: XGBoost in the stack line | true on 8 Nov (wired, unused) | removed from the stack |
| PHI-166 review, unlisted: "wire the two dormant news sources" | out of date | removed; the next step is S25 |

**Pattern:** before P6, every number from the 2025 report contradicted this code, and the
CV's F1 line and the "public" label were the two claims a reader could check and find
false. Since P6 Part 2 the CV and the case study state only what this repo shows, the
2025 F1 appears only as the report's unreproduced claim, and the two personal facts
(S11, S26) are Phil's own account.

---

## 8. Remaining plan, re-checked against the code

### M3b — FinBERT-only sentiment (PHI-83)

**Done in P2 (PHI-172, 12 Nov 2026), on the FNSPID slice instead of the old data.** VADER,
TextBlob, the vendor columns, `ensemble_*` and `sentiment_agreement` are gone. The score is
`sentiment_score` from FinBERT; the article count is `news_count`. The name collision
below no longer exists. The notes below are kept as the 8 Nov record.

- **Still right:** VADER and TextBlob are still in the path; dropping them is still the plan.
  The evidence for it already exists in `docs/analysis/finbert-vs-ensemble.md`.
- **Changed:** Phil's 7 Aug decision (remove `ensemble_sentiment_std` entirely; the mean
  becomes `sentiment_score` from FinBERT) supersedes the issue's "keep the names or redefine
  std" options. The issue still says three scorers and cites AUD-020; there are four
  scorers, and AUD-020 is the duplicate cache. Its verify commands still use `phil_venv`.
- **Missing:**
  - **Name collision.** `sentiment_score_mean/std/count` already exist as the Alpha Vantage
    columns, and they are 3 of the 11 sentiment features. A new FinBERT `sentiment_score`
    needs an explicit decision about the vendor columns: drop them, or rename one side.
  - Consumers to change together: `src/features/engineering.py:184-193` (interactions,
    including `sentiment_agreement`, today's top feature), `:290-292` (lag list),
    `sentiment_keywords` in `configs/config.yaml`, and the harness artifacts.
  - Re-scoring needs the gitignored raw news, which exists only on this laptop. M3b
    doesn't need to re-score, though: `finbert_score_mean` is already in the committed CSVs.
  - **Value question:** on the current data, any before/after comparison rests on 23 test
    samples. If M5 replaces the data, M3b's characterisation on the old data buys little.

### M4 — leakage fix (PHI-77)

- **Done by P3:** both leaks existed exactly as described (AUD-004) and were fixed in Phase C. AUD-022 was fixed in Phase B.
- **Changed:** file and line references are stale (`data_processor.py` → `src/data/loader.py`,
  `regression_main.py` → `main.py` handlers). Verify commands use `phil_venv` and
  `-m regression_model_predict_stock_price…`, which no longer exist. The "shared M3
  `evaluation/` splitter" was never built: `src/evaluation/` holds only plotting.
- **Missing:** a seed policy for TensorFlow (NEW-06), dollar-scale test metrics (NEW-05),
  persisted run logs and saved plots (NEW-04), and the classification correctness bugs
  (NEW-01, AUD-014, AUD-016, AUD-019) that shipped #2 and #4 also depend on.

### M5 — FNSPID migration (PHI-78)

- **Still right:** AUD-021 is the root cause of the 23-sample test set; more data is the
  only fix.
- **Changed:**
  - **Licence:** the issue says CC BY-SA 4.0. The dataset card and the GitHub `LICENSE`
    say **CC BY-NC 4.0** (non-commercial). A README note dated 24 Jul 2025 says commercial
    and research rights are "released". Plan on CC BY-NC (the stricter reading) and cite it.
  - **"IBM is present"** isn't confirmed by any official page. Unverified until the slice runs.
  - **Slicing:** there are no per-ticker files. News ships as one 23.2 GB CSV (plus a
    5.73 GB second CSV), so taking an IBM slice means downloading or streaming the whole
    file once. The issue's own rule says "stop and report" in that case. That decision
    is needed up front (see §9).
- **Missing:** use FNSPID's price file instead of yfinance (NEW-02 shows yfinance isn't
  reproducible); unify the two date windows (config comment says this is an M5 decision);
  write `data/README.md`; record the source file hash in the run log.

**Measured by P1 (PHI-171, 11 Nov 2026).** Full report: `docs/analysis/fnspid-coverage.md`.

- **Done:** the slice exists locally for 13 symbols (AAPL, NVDA, MSFT, GOOGL, AMZN, META,
  AVGO, TSLA, LLY, GOOG, FB, IBM, KO), with prices; `data/README.md` is written; both
  source hashes match Hugging Face; the row counts reconcile.
- **"IBM is present": yes, but thinly.** 1,099 articles, 2016–2020 plus 7 in 2023, 99%
  title-only. Projected test set: 86 days. IBM can't carry the headline result.
- **KO and NVDA can.** KO has news on 84% of trading days from 2010 to 2023 (581 projected
  test days). NVDA has 335. Every other listed ticker is under 300 on its own.
- **META has no rows and no price file.** FB has 433 rows, all in 2020.
- **Only 37% of the file's rows carry a symbol** (5.74M of 15.55M). The rest can't be
  tied to a ticker by the dataset's own field.
- **Article text is mostly absent before 2021 and always present from 2021.** Titles are
  in every row. This changes P2: score titles, or the train and test sets get different
  kinds of input.
- **The `Date` column has no time of day** (99.7% are `00:00:00 UTC`), so it can't show
  whether an article came out before the close. P2 must map articles to trading days
  conservatively.
- **"Use FNSPID's price file" needs a repair step first.** Each price file is two
  downloads joined in 2020 on different scales: `close` drops 74–95% on 2020-07-06 for
  AAPL, AMZN, TSLA and GOOG, and `adj close` jumps for every dividend payer. KO's `close`
  and both NVDA columns are clean.
- **The audit's "Cyrillic in a numeric column" trap wasn't found.** The first column is
  numeric or blank in all 15.5M rows. Cyrillic text sits in `Publisher`, in no-symbol rows.

**Done by P2 (PHI-172, 12 Nov 2026).** Full report: `docs/analysis/p2-results.md`.

- **The classification pipeline runs on the slice:** KO, 2010-01-04 to 2023-12-28, FNSPID
  `open`/`high`/`low`/`close`/`volume` (continuous for KO and NVDA; `adj close` unused).
- **Titles only, FinBERT only.** 22,383 titles scored in under 6 minutes on the CPU
  (61 distinct titles a second). A second run reproduced the daily files byte for byte.
- **The day rule** holds each article until the next trading day (§3), which closes
  risk 2b. **Same-date repeats** count once (KO 157, NVDA 154).
- **Both targets exist**; the strict one (close above the same day's open) is the headline.
- **Result: no measurable effect** in the headline and in all three comparison runs (§5).
- **Still to do from this list:** unify the two pipelines' date windows (regression is
  still IBM 2020–2023, since P4 from FNSPID's IBM file), and a run log under `artifacts/` (P4). P2 writes
  its run record to `docs/analysis/p2-results-data.json`.

### M6 — honest README (PHI-79)

- **Still right:** the README is fabricated and describes the pre-M3a layout throughout.
  "Rewrite from scratch" is correct.
- **Changed:** the invocation to document is now `python main.py regression-*`, not the
  `-m …regression_main` form the issue names.
- **Missing:** shipped #5 needs the CV and case study updated (philsanjaya-dev repo), and
  the repo made public. A one-command reproduction path and a clean-clone test aren't
  scoped anywhere.

---

## 9. Sizing

### FNSPID (measured by P1, 11 Nov 2026)

| Item | Measured |
|---|---|
| News file | 23,232,979,597 bytes; SHA-256 `1a7a3eb8…c4da`, equal to Hugging Face's |
| Price archive | 589,525,596 bytes; SHA-256 `03da4fce…ab91`, equal to Hugging Face's; 7,693 price files plus 7,694 macOS debris entries; 2.9 GB unpacked |
| Transfer | news 483 s (about 48 MB/s), prices 15 s, one attempt each |
| The pass | 131 s for 15,549,299 rows with Python's `csv` module; hashing 23 GB took under a minute |
| Rows | 5,744,672 with a symbol (8,552 symbols), 9,804,627 without, 0 rejected |
| Slice on disk | 401 MB of news for 13 symbols, 9 MB of prices, the 562 MB zip kept; the 23 GB file deleted |
| Peak disk | about 24.2 GB |
| Parquet | the official dataset offers none, so the full CSV was transferred |

The table below is the pre-download estimate from the audit, kept for comparison.
Differences found: the news file has a twelfth column (`Unnamed: 0`, first); the price
columns are lower-case and their order varies by file; the mixed-type quirk wasn't found
in this file.

### FNSPID as documented (from official documentation, before the download)

Sources: Hugging Face `Zihan1004/FNSPID` card and file listing, GitHub
`Zdong104/FNSPID_Financial_News_Dataset` README and LICENSE, arXiv 2402.06698.

| Item | Value |
|---|---|
| Total | 29.6 GB |
| News | `Stock_news/nasdaq_exteral_data.csv` 23.2 GB; `Stock_news/All_external.csv` 5.73 GB |
| Prices | `Stock_price/full_history.zip` 590 MB (internal layout not documented) |
| Scale | 15.7M news records, 29.7M price rows, 4,775 S&P 500 companies, 1999–2023 |
| News columns | `Date`, `Article_title`, `Stock_symbol`, `Url`, `Publisher`, `Author`, `Article`, `Lsa_summary`, `Luhn_summary`, `Textrank_summary`, `Lexrank_summary`. Many rows have only a title (summaries null in the viewer preview). |
| Price columns | Date, Open, High, Low, Close, Adj Close, Volume (from Yahoo Finance) |
| Licence | CC BY-NC 4.0 (card + LICENSE); a README note of 24 Jul 2025 says rights are "released" |
| Access | open, not gated; direct HTTPS links (`…/resolve/main/…?download=true`) or `wget` per the README |
| Known quirk | the HF viewer fails on mixed types (Cyrillic text in a numeric column), so read with `dtype=str` |

**How the slice is taken:** `tools/fnspid_slice.py` (see `data/README.md`). It downloads
the file, checks its hash, reads it once with Python's `csv` module keeping every cell as
text, writes one CSV per ticker to `data/raw/fnspid/news/`, and deletes the 23 GB file.
Per-ticker counts for all 8,552 symbols are in `docs/analysis/fnspid-symbol-year-counts.csv`.

### FinBERT throughput on this laptop (CPU, measured)

Command (repo root; script kept outside the repo):

```bash
HF_HUB_OFFLINE=1 ./.venv/Scripts/python finbert_throughput.py . 600
```

It scores the first 600 IBM-2023 articles through the pipeline's own
`SentimentAnalyzer.analyze_finbert`, one text per call, after a 5-call warm-up.
torch 2.13.0+cpu, 14 threads, model load 0.55 s.

| Input | Mean tokens | Time | Texts/s |
|---|---|---|---|
| Title only | 30.0 | 13.18 s | **45.5** |
| Title + summary (what `analyze-sentiment` feeds it) | 66.8 | 21.63 s | **27.7** |
| Title + summary, batches of 32 | 66.8 | 25.30 s | 23.7 (padding makes batching slower here) |

**Scoring a slice** (*estimate*, made before P1 for 10k–20k articles. Measured since:
KO has 10,521 articles and NVDA 11,862, so the estimate holds for them; IBM has 1,099):

| Text scored | Rate | 10k articles | 20k articles |
|---|---|---|---|
| Titles | 45.5/s | 4 min | 7 min |
| Title + LSA summary (~67 tokens) | 27.7/s | 6 min | 12 min |
| Full article truncated to 512 tokens (~7.7× the tokens; *extrapolated*) | ~3.5/s | ~0.8 h | ~1.6 h |

Scoring isn't the bottleneck. Nor, as measured, is the download (8 minutes).

**What CUDA torch on the RTX 4050 would change** (*estimate only*): BERT-base inference on a
6 GB laptop GPU typically runs 10–30× faster than this CPU, so a few hundred to ~1,000
short texts/s. That saves at most ~1.5 h, and only if full articles are scored. Costs: the
torch pin changes to a `+cuXXX` build from the PyTorch index (the global rules require that
in the README), the venv grows by ~2–3 GB, and GPU results differ slightly from the CPU baseline.
TensorFlow regression gains nothing (no GPU on native Windows). **Recommendation: stay on CPU.**

---

## 10. Risks

1. **FNSPID coverage is now known, and it is uneven** (P1). IBM is too thin (86 projected
   test days). KO (581) and NVDA (335) clear the 300-day yardstick; nothing else listed
   does alone. Choosing KO changes the project's headline ticker.
2. **FNSPID's prices have a seam in 2020** (P1). Used as they are, they put a false
   74–95% one-day drop into AAPL, AMZN, TSLA and GOOG, and a false jump into every
   dividend payer's `adj close`. They must be repaired or re-sourced before modelling.
2a. **FNSPID's news changes character in 2021** (P1): title-only before, full text after.
   A model fed article text would train and test on different kinds of input.
2b. **FNSPID's dates carry no time of day** (P1), so a careless join leaks next-day
   information into the features. *Closed by P2's day rule:* an article is used no earlier
   than the trading day after its date. The cost is that some news is used a day late.
3. **Licence ambiguity** (BY-NC vs "rights released"). Non-commercial portfolio use fits
   either reading; don't commit raw article text (matches the current policy for Alpha
   Vantage dumps).
4. **yfinance drift** (NEW-02): any path that downloads prices at run time can't reproduce. **Closed by P4 Phase B:** no code downloads prices.
5. **The real effect may be null. P2 measured exactly that:** on 598 KO test days the
   enhanced model scored 50.8%, the baseline 48.8% and the majority guess 50.7%; the
   interval for the difference (−1.8 to +6.0 points) includes zero. The README and the CV
   must say so. An effect smaller than about 4 points can't be seen on this test set.
   *As written on 8 Nov:* Today both AUCs sit below 0.5. With honest data and no
   leakage, sentiment may add nothing measurable; the README must be allowed to say so.
   P1 adds the bar to clear: every listed ticker closed up on 52–54% of days, so "always
   guess up" scores 53.9% in KO's test window. Report it beside every accuracy figure.
6. **TensorFlow nondeterminism** (NEW-06). Mostly closed on this laptop by P3: training
   is seeded with deterministic ops on, and a seed run twice in one command gives
   identical predictions. **Not fully closed:** P4 found that separate runs of the same
   seed on this laptop can differ in about the seventh decimal place of a dollar (3
   results in 13 runs; cause unknown, PHI-182). On GitHub's Windows machine (P6, 8 Dec)
   the largest difference from the reference was $0.000001, inside the $0.01 tolerance.
   Not checked on macOS or Linux.
6b. **The forecaster loses to a naive forecast** (P3). Honest test MAE $2.73 against $1.80,
   on all five seeds. Any public claim about the forecaster has to say so, and P7's go
   decision should weigh it (notes in §9 of the leakage report).
7. **`pandas_ta` will break on pandas 4** (`Pandas4Warning`); safe while pinned.
8. **Raw Alpha Vantage news exists only on this laptop**, and the key is revoked. Since
   P2 nothing depends on it. The FNSPID slice is also only on this laptop, but it can be
   rebuilt from Hugging Face with `tools/fnspid_slice.py`.
8a. **The baseline is weak** (P2). The price-only random forest is below the majority
   guess in all four runs, so "enhanced beats baseline" would be a low bar even if it
   were met. The verdict rule's second condition (beat the majority guess) covers this.
8b. **A printed line contradicted the verdict** (P2). Closed by P3 Phase A: `train-models`
   now prints the rule's verdict (AUD-019 fixed).
9. **Public-facing claims are wrong today** (C1, C8, S1–S3, S8, S9). Every week the CV
   circulates with them is exposure.
10. **Scope creep.** The regression pipeline isn't part of the sentiment question. Fixing its
    leakage is cheap, but extending it isn't needed to ship.

---

## 11. Proposed shortest path to shipped (recommendations only)

Sizes: S ≤ ½ day, M ≈ 1 day, L ≈ 2 days of focused work. Total ≈ 5–6 days plus the
download. Phil and chat Claude decide.

**Status, 11 Nov 2026:** the five open decisions at the end of this section are all made
(recorded on PHI-166 and PHI-171): FNSPID is accepted under CC BY-NC 4.0; a wide ticker
set was sliced and the first ticker is chosen from the coverage report; M3b is folded
into P2; the regression pipeline gets its leakage fixed and nothing more; P0 moves to the
end and joins P6. The milestones are PHI-171 (P1) to PHI-176 (P6).
**P1 is done; Phil decided go, KO first and NVDA second (12 Nov).**
**Status, 26 Nov 2026:** P1 to P4 are done and reviewed. **P5 is done and awaits review**
(see the P5 update at the top); the README's wording goes to Phil to read. P6 (claims
sync, go public) is what remains.
**Status, 16 Dec 2026:** P6 is done and awaits review: the repo is public, and the CV
and the case study carry this repo's results (§7).
**P2 was done on 12 Nov.** Its result: no measurable effect of sentiment,
in the pre-declared headline and in all three comparison runs.

| # | Milestone | Size | What it proves | Shipped item |
|---|---|---|---|---|
| P0 | **Stop the bleeding (Phil, outside this repo).** Reword CV C1/C8 and case study S1–S3/S8/S9 to what the code shows today, or mark them "being re-run". | S | public claims stop being false while work continues | #5 (interim) |
| P1 | **FNSPID feasibility and slice.** Stream the news CSV once; extract IBM (plus 1–2 backup tickers) for e.g. 2010–2023, and prices from `full_history.zip`; write `data/README.md` and the source hashes. Report counts per year, trading-day coverage and projected test-set size. **Go/no-go gate before any modelling.** | M (+ download) | the data can support hundreds of test samples | #3 |
| P2 | **FinBERT-only sentiment on the FNSPID slice** (M3b folded into M5). Score titles (+ LSA summary where present); drop VADER, TextBlob and the vendor columns; resolve the `sentiment_score` naming; fix NEW-01 and NEW-03 in the same feature pass; commit the small derived daily-score file so clones don't re-score. *Added by P1's findings:* repair the 2020 price seam; score titles for every row, since summaries exist only where article text does, which is rarely before 2021; map each article to a trading day it can't leak into; report the majority-guess baseline. | L | one truthful scorer on enough data; deterministic inputs for a clone | #3, #1 |
| P3 | **Leakage and correctness** (M4, widened). One chronological train/val/test splitter for both pipelines; scalers fit on train only; early stopping on validation; TF seeded; fix AUD-014/016/019/022; dollar-scale test metrics. Capture leaky vs honest numbers. | M | no leakage, metrics you can defend | #2 |
| P4 | **Reproducibility.** Run log (git SHA, dirty flag, data hash, config, seed, metrics, runtime) to `artifacts/`; save plots; one command (e.g. `main.py reproduce`) that builds data from the committed slice and runs both pipelines; prove it in a clean clone. | M | a stranger gets the same numbers | #1 |
| P5 | **Honest README** (M6). Every number from a P4 run log; the leakage before/after; the sample size; null results stated plainly. | S–M | README matches captured output | #4 |
| P6 | **Claims sync and go public.** Update CV and case study from the P5 numbers; Phil makes the repo public after a last history check (scrub the local path in the audit doc). | S | every external claim is true | #5 |

**Why this order:** P1 is the largest unknown and decides whether P2–P5 are worth doing as
planned, so it goes first. M3b on the old data is skipped because its result would rest on
23 samples. P3 doesn't depend on P1 and could run in parallel if Phil wants.

**All three questions below are closed:** the three packages left in P4, the price
files were committed in P4, and P5 deleted the collector, its verb and the four old CSVs.

**Open after P2, for Phil and chat Claude (as written on 12 Nov):** whether `vaderSentiment`, `textblob` and
`nltk` leave `requirements.txt` (unused now); what happens to the unused Alpha Vantage
collector, its `collect-news` verb and the four old CSVs (P5); whether FNSPID price files
for KO and NVDA may be committed so a clone can run `train-models` (P4).

**Decisions as first listed on 8 Nov (all since made; see the status note above):**
1. Accept CC BY-NC 4.0 for FNSPID, and the one-time 23 GB transfer?
2. Which tickers and years for the slice? Suggest IBM 2010–2023 first, KO as backup.
3. Fold M3b into M5 (skip the characterisation on the 23-sample data)?
4. Keep the regression pipeline in "shipped" (fix leakage only), or drop it from the claims?
5. P0: reword the CV/case study now, or wait for P5's numbers?
