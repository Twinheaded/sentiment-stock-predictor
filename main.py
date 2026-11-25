"""
COS30018: Sentiment-Based Stock Price Movement Prediction
Main execution pipeline.

The classification pipeline (since P2, PHI-172) runs on the FNSPID slice:
1.  Sentiment Analysis: scores the ticker's FNSPID news titles with FinBERT
    and aggregates them to one row per trading day.
2.  Modeling & Evaluation: combines the daily scores with FNSPID prices,
    trains a baseline model (no sentiment) and an enhanced model
    (with sentiment), and compares them.

Usage:
    - To run both steps:
      python main.py run-all

    - To run individual steps:
      python main.py analyze-sentiment
      python main.py train-models

    - The one command (P4): run both pipelines from the committed data and
      compare the numbers with the committed reference log:
      python main.py reproduce

    - Another ticker from the slice (it needs a company_keywords entry):
      python main.py analyze-sentiment --ticker NVDA

    - `collect-news` is the old Alpha Vantage collector. Nothing in the
      pipeline reads its output any more.
"""

import argparse
import copy
import json
import os
import sys
import pandas as pd

# Force UTF-8 stdout/stderr so status glyphs (✓/✗/⚠) print correctly on a
# default Windows console and when output is piped or redirected (cp1252),
# without requiring PYTHONUTF8 to be set externally.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# --- Import Project Modules ---
from src.config.loader import load_config
from src.config.paths import REPO_ROOT
from src.sentiment.collector import SentimentDataCollector
from src.evaluation.comparison import compare_models, format_comparison
from src.models.experiment import prepare_data, run_experiment
from src.run_log import RunLog

from dotenv import load_dotenv

# Load credentials from a local .env file if present (see .env.example).
# No-op when .env is absent, so offline steps need no credentials at all.
load_dotenv()

config = load_config("classification")

# Where run logs and plots go. None means the default, artifacts/runs/
# (src/config/paths.py). `--runs-dir` sets it for one run.
RUNS_DIR = None

# Warnings are deliberately NOT suppressed. A process-wide
# warnings.filterwarnings("ignore") used to sit here (and in three modules),
# which is what hid the pandas 3.0 fillna deprecations until a test finally
# caught them. If output noise becomes a problem, scope a filter to the
# specific category and module -- never blanket-ignore again.

# --- Helper Functions ---

def print_header(title):
    """Prints a formatted header."""
    print("\n" + "=" * 70)
    print(f" {title.upper()} ".center(70, "="))
    print("=" * 70)


def check_api_keys():
    """Loads the Alpha Vantage API key from the environment.

    Reads ALPHA_VANTAGE_API_KEY from the environment (a local .env file is
    loaded automatically at startup; see .env.example). Exits with a clear,
    named message if the key is missing, rather than raising a traceback.
    """
    print("Checking for API keys...")
    api_key = os.environ.get("ALPHA_VANTAGE_API_KEY", "").strip()
    if not api_key:
        print("✗ Error: ALPHA_VANTAGE_API_KEY is not set.")
        print(
            "Set it in your environment, or copy .env.example to .env "
            "and add your Alpha Vantage API key."
        )
        sys.exit(1)
    print("✓ API key loaded.")
    return api_key


def check_file_exists(filepath, instruction):
    """Checks if a required file exists before proceeding."""
    if not os.path.exists(filepath):
        print(f"✗ Error: Required file not found: {filepath}")
        print(f"Please run `python main.py {instruction}` first.")
        return False
    print(f"✓ Found required file: {filepath}")
    return True


# --- Pipeline Step 1: Data Collection ---

def step_1_collect_news(api_key):
    """
    (PDF: Data Collection & Preprocessing)
    Collects raw news articles from Alpha Vantage.

    Legacy since P2 (PHI-172): the pipeline now reads the FNSPID slice, and
    nothing reads the file this step writes.
    """
    print_header("Step 1: Data Collection")
    os.makedirs(config.NEWS_CACHE_DIR, exist_ok=True)
    collector = SentimentDataCollector(ticker=config.TICKER)

    print(
        f"Collecting news for {config.TICKER} from {config.START_DATE} to {config.END_DATE}..."
    )
    news_df = collector.collect_alpha_vantage_news(
        api_key=api_key,
        start_date=config.START_DATE,
        end_date=config.END_DATE,
    )

    if news_df.empty:
        print("✗ No news articles collected. Check API key or date range.")
        sys.exit(1)

    news_df.to_csv(config.RAW_NEWS_FILE, index=False)
    print(f"✓ Saved {len(news_df)} articles to {config.RAW_NEWS_FILE}")


# --- Pipeline Step 2: Sentiment Analysis ---

# Counts and timings from the scoring step, one entry per ticker. Numbers only.
SCORING_STATS_FILE = REPO_ROOT / "docs" / "analysis" / "p2-scoring-stats.json"


def _without_timings(value):
    """A copy with every timing left out (keys naming seconds)."""
    if isinstance(value, dict):
        return {key: _without_timings(item) for key, item in value.items()
                if "second" not in key}
    if isinstance(value, list):
        return [_without_timings(item) for item in value]
    return value


def merge_scoring_stats(stats, result, check):
    """Merge one ticker's scoring result into the stats. Returns
    ``(stats, changed)``.

    The stats file is tracked. A run's timings differ every time, so if
    nothing but timings would change, the stats are returned as they
    were and ``changed`` is False (NEW-07): running the verb again on
    unchanged scores doesn't dirty the repo. Each run's own timings are
    in its run log.
    """
    updated = copy.deepcopy(stats)
    entry = updated.setdefault(result["ticker"], {})
    if check:
        entry["repeat_check"] = result["repeat_check"]
        entry["repeat_check_seconds"] = result["total_seconds"]
    else:
        # New scores make an earlier repeat check out of date. The same
        # scores leave it valid, so it is compared without it.
        repeat = {key: entry.pop(key) for key in
                  ("repeat_check", "repeat_check_seconds") if key in entry}
        before = copy.deepcopy(entry)
        entry.update(result)
        if _without_timings(entry) == _without_timings(before):
            entry.update(repeat)
    if _without_timings(updated) == _without_timings(stats):
        return stats, False
    return updated, True


def _save_scoring_stats(result, check):
    """Merge one ticker's scoring result into the committed stats file.
    Returns True if the file was written."""
    stats = {}
    if SCORING_STATS_FILE.exists():
        stats = json.loads(SCORING_STATS_FILE.read_text(encoding="utf-8"))
    stats, changed = merge_scoring_stats(stats, result, check)
    if not changed:
        return False
    SCORING_STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCORING_STATS_FILE.write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def step_2_analyze_sentiment(check=False):
    """
    (PDF: Sentiment Analysis)
    Scores the configured ticker's FNSPID news titles with FinBERT (the only
    scorer) and aggregates them to one row per trading day.

    With check=True nothing is overwritten: the titles are scored again and
    compared with the saved scores.
    """
    print_header("Step 2: Sentiment Analysis (FinBERT)")
    # Imported here so `train-models` never loads torch.
    from src.sentiment.scoring import score_ticker

    try:
        # FinBERT scoring draws no random numbers, so there is no seed.
        run = RunLog("analyze-sentiment", config=config, seed={},
                     input_files=[config.NEWS_FILE, config.PRICE_FILE],
                     runs_dir=RUNS_DIR)
    except FileNotFoundError as error:
        print(f"✗ Error: {error}")
        sys.exit(1)
    with run:
        _analyze_sentiment(run, score_ticker, check)


def _analyze_sentiment(run, score_ticker, check):
    """The body of `analyze-sentiment`, inside its run log."""
    try:
        result = score_ticker(config, check=check)
    except FileNotFoundError as error:
        print(f"✗ Error: {error}")
        sys.exit(1)

    # The result holds counts, timings and file hashes: numbers only, no text.
    run.add_metrics(check_only=check, **result)
    articles = result["articles"]
    print(f"  Titles scored:             {result['scoring']['titles']} "
          f"({result['scoring']['distinct_titles_scored']} distinct, "
          f"{result['scoring']['seconds']} s)")
    print(f"  Same-date repeats:         {articles['same_date_repeats_all_rows']}")
    print(f"  Counted in the daily file: {articles['counted_in_daily_file']}")
    print(f"  Trading days / with news:  {articles['trading_days_in_period']} / "
          f"{articles['days_with_news']}")
    if _save_scoring_stats(result, check):
        print(f"✓ Scoring stats saved to {SCORING_STATS_FILE}")
    else:
        print(f"✓ Scoring stats unchanged apart from timings; "
              f"{SCORING_STATS_FILE} not rewritten")


# --- Pipeline Step 3: Modeling & Evaluation ---

def step_3_train_models():
    """
    (PDF: Feature Engineering, Modelling, Evaluation)
    Trains and evaluates the baseline and enhanced classification models.
    """
    print_header("Step 3: Feature Engineering & Modeling")
    print(f"Ticker {config.TICKER}, {config.START_DATE} to {config.END_DATE}, "
          f"target: {config.TARGET}, articles: {config.ARTICLE_FILTER}")
    if not os.path.exists(config.PRICE_FILE):
        print(f"✗ Error: Required file not found: {config.PRICE_FILE}")
        print("Build the FNSPID slice first (see data/README.md).")
        sys.exit(1)
    print(f"✓ Found required file: {config.PRICE_FILE}")
    if not check_file_exists(config.DAILY_SENTIMENT_FILE, "analyze-sentiment"):
        sys.exit(1)

    with RunLog("train-models", config=config,
                seed={"interval_seed": config.INTERVAL_SEED},
                input_files=[config.PRICE_FILE, config.DAILY_SENTIMENT_FILE],
                runs_dir=RUNS_DIR) as run:
        _train_models(run)
    return run


def _train_models(run):
    """The body of `train-models`, inside its run log."""
    # 1. Load, merge and engineer features
    print("Loading and merging FNSPID prices with daily sentiment scores...")
    merged_df, data = prepare_data(config)
    print(f"✓ Created merged dataset with {len(merged_df)} trading days.")
    print(f"✓ Feature engineering complete.")
    print(f"  Train/Val/Test split: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}")
    run.add_metrics(
        trading_days=len(merged_df),
        samples={"train": len(data["X_train"]), "validation": len(data["X_val"]),
                 "test": len(data["X_test"])})

    if len(data['X_train']) < 10 or len(data['X_test']) < 2:
        print(f"✗ Error: Not enough data to train and test a model.")
        print(f"  - Final clean dataset size: {len(data['X_train']) + len(data['X_val']) + len(data['X_test'])} samples")
        print(f"  - Training samples: {len(data['X_train'])}")
        print(f"  - Test samples: {len(data['X_test'])}")
        print("\nThis is likely because the ticker has too few days with news.")
        print("Try a different stock ticker or a longer date range.")
        sys.exit(1)

    print(f"  Test window: {data['dates_test'].iloc[0].date()} to "
          f"{data['dates_test'].iloc[-1].date()}")
    up_share = float(data["y_test"].mean())
    run.add_metrics(
        test_days=len(data["X_test"]),
        test_window={"first": str(data["dates_test"].iloc[0].date()),
                     "last": str(data["dates_test"].iloc[-1].date())},
        up_days_share_in_test=up_share)
    print(f"  Up days in the test window: {up_share * 100:.1f}% "
          f"(always guessing the more common direction scores "
          f"{max(up_share, 1 - up_share) * 100:.1f}%)")

    # 2. Train Baseline (No Sentiment) and Enhanced (With Sentiment)
    print_header("Training Baseline And Enhanced Models")
    outcome = run_experiment(config, data=data)
    print(f"\nBaseline uses {len(outcome['baseline_features'])} features; "
          f"enhanced adds {len(outcome['sentiment_features'])} sentiment features.")
    baseline_metrics = outcome["baseline"]["metrics"]
    enhanced_metrics = outcome["enhanced"]["metrics"]
    enhanced_model = outcome["enhanced"]["model"]
    run.seed["model_random_state"] = enhanced_model.random_state
    run.add_metrics(
        features={"baseline": len(outcome["baseline_features"]),
                  "sentiment": len(outcome["sentiment_features"])},
        baseline=baseline_metrics, enhanced=enhanced_metrics)

    # 3. Evaluation & Comparison
    print_header("Model Comparison (Sentiment vs. No Sentiment)")
    comparison_df = pd.DataFrame([
        {"Model": "Baseline (No Sentiment)", **baseline_metrics},
        {"Model": "Enhanced (With Sentiment)", **enhanced_metrics},
    ])
    metrics_to_show = ['Model', 'accuracy', 'precision', 'recall', 'f1', 'auc']
    print(comparison_df[metrics_to_show].to_string(index=False))

    print("\n" + "-" * 70)
    print(" Added Value of Sentiment Data ".center(70, "-"))
    print("-" * 70)
    f1_diff = enhanced_metrics["f1"] - baseline_metrics["f1"]
    auc_diff = enhanced_metrics["auc"] - baseline_metrics["auc"]
    print(f"F1 difference (enhanced - baseline):       {f1_diff:+.4f}")
    print(f"ROC AUC difference (enhanced - baseline):  {auc_diff:+.4f}")

    # The verdict is the rule fixed on PHI-172 before any result existed
    # (src/evaluation/comparison.py), not a threshold on a metric (AUD-019).
    summary = compare_models(
        data["y_test"],
        outcome["baseline"]["pred"],
        outcome["enhanced"]["pred"],
        n_resamples=config.INTERVAL_RESAMPLES,
        seed=config.INTERVAL_SEED,
        level=config.INTERVAL_LEVEL,
    )
    print()
    for line in format_comparison(summary):
        print(line)
    run.add_metrics(comparison=summary, verdict=summary["verdict"])

    print_header("Enhanced Model Feature Importance")
    enhanced_model.get_feature_importance(data["feature_names"], top_n=20)


# --- Regression Pipeline: LSTM/GRU sequence forecasting ---
#
# These handlers own the regression entry-point logic that used to live in
# src/models/regression_main.py; src/models/regression.py is now model code
# only.
#
# TensorFlow is imported lazily INSIDE each handler rather than at module
# scope. Keras costs ~10s to import and the classification steps above have no
# use for it -- a top-level import would make `train-models` slower and give it
# a hard TF dependency it does not currently have.
#
# Each handler binds its own `reg_config`: the module-level `config` is the
# CLASSIFICATION namespace, and these need the regression one (notably a
# different START_DATE).

def _load_forecaster_data(reg_config):
    """The forecaster's data, as every regression verb loads it."""
    from src.data.loader import load_and_process_data

    return load_and_process_data(
        reg_config.PRICE_FILE,
        reg_config.START_DATE,
        reg_config.END_DATE,
        n_steps=reg_config.N_STEPS,
        feature_columns=reg_config.FEATURE_COLUMNS,
        lookup_step=reg_config.LOOKUP_STEP,
        test_size=reg_config.TEST_SIZE,
        validation_size=reg_config.VALIDATION_SIZE,
        split_leftover=reg_config.SPLIT_LEFTOVER,
        price_repair=reg_config.PRICE_REPAIR,
    )


def run_regression_predict():
    """Train the DL model, report test metrics, then plot backtest + forecast."""
    reg_config = load_config("regression")

    print("--- Running Future Prediction ---")
    with RunLog("regression-predict", config=reg_config,
                seed={"seed": reg_config.SEED},
                input_files=[reg_config.PRICE_FILE], runs_dir=RUNS_DIR) as run:
        _regression_predict(run, reg_config)
    return run


def _regression_predict(run, reg_config):
    """The body of `regression-predict`, inside its run log."""
    from src.evaluation.visualization import plot_backtest_and_forecast
    from src.models.forecaster import (
        describe_split,
        evaluate_forecaster,
        forecaster_metrics,
        format_test_report,
        settings_from_config,
        train_forecaster,
    )

    data = _load_forecaster_data(reg_config)

    # Early stopping and the learning-rate schedule watch the validation set.
    # The test set is only scored, below.
    print(f"Seed: {reg_config.SEED}")
    print(describe_split(data))
    model, record = train_forecaster(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        **settings_from_config(reg_config))
    evaluation = evaluate_forecaster(
        model, data["X_test"], data["y_test"],
        reg_config.FEATURE_COLUMNS, data["scalers"]["Close"])
    print(format_test_report(evaluation))
    run.add_metrics(**forecaster_metrics(data, record, evaluation))
    forecast = plot_backtest_and_forecast(
        model, data, reg_config,
        save_path=run.plot_path("backtest_and_forecast.png"))
    run.add_metrics(forecast=forecast)


def run_regression_test():
    """Run the hyperparameter experiment sweep."""
    reg_config = load_config("regression")

    print("--- Running Model Tester ---")
    with RunLog("regression-test", config=reg_config,
                seed={"seed": reg_config.SEED},
                input_files=[reg_config.PRICE_FILE], runs_dir=RUNS_DIR) as run:
        _regression_test(run, reg_config)


def _regression_test(run, reg_config):
    """The body of `regression-test`, inside its run log."""
    from src.models.forecaster import (
        describe_split,
        evaluate_forecaster,
        forecaster_metrics,
        format_test_report,
        settings_from_config,
        train_forecaster,
    )

    data = _load_forecaster_data(reg_config)
    results = []
    print(f"Seed: {reg_config.SEED}")
    print(describe_split(data))

    for exp_config in reg_config.EXPERIMENTS:
        print(f"--- Running Experiment: {exp_config['name']} ---")
        # "Validation" below is the validation set, in scaled units. The test
        # set is scored separately, in dollars (NEW-05).
        model, record = train_forecaster(
            data["X_train"], data["y_train"], data["X_val"], data["y_val"],
            verbose=0,
            **settings_from_config(
                reg_config,
                n_layers=exp_config["n_layers"],
                layer_size=exp_config["layer_size"],
                layer_type=exp_config["layer_type"],
                batch_size=exp_config["batch_size"],
                epochs=exp_config["epochs"]))
        final_val_loss = record["val_loss"][-1]
        final_val_mae = record["val_mae_scaled"][-1]
        final_val_rmse = record["val_rmse_scaled"][-1]
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Validation MAE: {final_val_mae:.4f}")
        print(f"Final Validation RMSE: {final_val_rmse:.4f}")
        evaluation = evaluate_forecaster(
            model, data["X_test"], data["y_test"],
            reg_config.FEATURE_COLUMNS, data["scalers"]["Close"])
        print(format_test_report(evaluation))
        results.append({
            "name": exp_config['name'],
            "validation_loss": final_val_loss,
            "validation_mae": final_val_mae,
            "validation_rmse": final_val_rmse,
            "test_mae_dollars": evaluation["model"]["mae"],
            "test_rmse_dollars": evaluation["model"]["rmse"],
            "naive_mae_dollars": evaluation["naive"]["mae"],
        })
    print("\n--- Experiment Results ---")
    results_df = pd.DataFrame(results, columns=[
        'name', 'validation_loss', 'validation_mae', 'validation_rmse',
        'test_mae_dollars', 'test_rmse_dollars', 'naive_mae_dollars'])
    results_df = results_df.sort_values(by="validation_loss")
    print(results_df)
    run.add_metrics(experiments=results, **forecaster_metrics(data))


def run_regression_ensemble():
    """Train the DL + SARIMA ensemble and plot the comparison."""
    from src.models.ensemble import config as reg_config
    from src.models.ensemble import run_ensemble_prediction

    with RunLog("regression-ensemble", config=reg_config,
                seed={"seed": reg_config.SEED},
                input_files=[reg_config.PRICE_FILE], runs_dir=RUNS_DIR) as run:
        run_ensemble_prediction(run=run)


# --- The one command: both pipelines, compared with the reference log ---

# The numbers a clone should get. Tracked; written only by
# `python main.py reproduce --write-reference`, from a clean tree.
REFERENCE_FILE = REPO_ROOT / "docs" / "analysis" / "reproduce-reference.json"


def run_reproduce(write_reference=False):
    """Run both pipelines from the committed data and compare the numbers
    with the committed reference log.

    Runs `train-models` and `regression-predict` exactly as configured. Each
    writes its own run log; both land in one folder,
    artifacts/runs/<date>-<time>_reproduce/, next to the comparison.

    Exits 0 on a match and 1 on a mismatch. With write_reference=True it
    writes the reference log instead of comparing, and refuses unless the
    git tree is clean.
    """
    global RUNS_DIR
    import datetime

    import matplotlib

    # Plots are saved to files; no window is opened, so the command never
    # waits for someone to close one.
    matplotlib.use("Agg")

    from src import reproduce
    from src.config.paths import RUNS_DIR as default_runs_dir
    from src.run_log import environment, git_state

    reg_config = load_config("regression")
    git = git_state()          # the code's state before anything runs
    if write_reference and git["git_dirty"] is not False:
        print("✗ Error: a reference log can only be written from a clean git "
              "tree, so that it names the commit whose code produced it.")
        print(f"  Changed files: {git['git_changed_files']}")
        sys.exit(1)
    if not write_reference and not REFERENCE_FILE.exists():
        print(f"✗ Error: reference log not found: {REFERENCE_FILE}")
        sys.exit(1)

    from pathlib import Path
    started = datetime.datetime.now()
    folder = (Path(RUNS_DIR) if RUNS_DIR else default_runs_dir) / (
        f"{started:%Y%m%d-%H%M%S}_reproduce")
    RUNS_DIR = folder

    print_header("Reproduce 1 of 2: classification (train-models)")
    classification_run = step_3_train_models()
    print_header("Reproduce 2 of 2: forecaster (regression-predict)")
    regression_run = run_regression_predict()

    result = reproduce.summarise(
        json.loads(classification_run.path.read_text(encoding="utf-8")),
        json.loads(regression_run.path.read_text(encoding="utf-8")))

    if write_reference:
        reference = reproduce.build_reference(
            result, git=git,
            command="python main.py reproduce --write-reference",
            environment=environment(),
            tolerance_dollars=reg_config.REPRODUCE_TOLERANCE_DOLLARS)
        REFERENCE_FILE.write_text(
            json.dumps(reference, indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n")
        print_header("Reproduce: reference log written")
        print(f"✓ {REFERENCE_FILE}")
        print(f"  from git commit {git['git_commit']} (clean tree)")
        return

    reference = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    comparison = reproduce.compare(result, reference)
    (folder / "comparison.json").write_text(
        json.dumps({"this_run": {"git_commit": git["git_commit"],
                                 "git_dirty": git["git_dirty"]},
                    "reference_git_commit": reference["produced_by"]["git_commit"],
                    **comparison}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")

    print_header("Reproduce: result")
    tree = {False: "clean tree", True: "tree has uncommitted changes",
            None: "not a git repo"}[git["git_dirty"]]
    print(f"This run:      git commit {str(git['git_commit'])[:7]}, {tree}.")
    for line in reproduce.format_comparison(comparison, reference):
        print(line)
    print(f"Run logs and plots: {folder}")
    if not comparison["match"]:
        sys.exit(1)


# --- Main Execution ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Stock prediction pipelines: sentiment-based classification "
            "and sequence-based regression forecasting."
        )
    )
    parser.add_argument(
        "action",
        choices=[
            # classification pipeline
            "collect-news",
            "analyze-sentiment",
            "train-models",
            "run-all",
            # regression pipeline
            "regression-predict",
            "regression-test",
            "regression-ensemble",
            # both pipelines, compared with the reference log
            "reproduce",
        ],
        help="The pipeline step to run.",
    )
    parser.add_argument(
        "--ticker",
        help=(
            "Classification verbs only: use this ticker instead of the one "
            "in configs/config.yaml."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "analyze-sentiment only: score again and compare with the saved "
            "scores instead of overwriting them."
        ),
    )
    parser.add_argument(
        "--runs-dir",
        help=(
            "Folder for this run's log and plots, instead of artifacts/runs/."
        ),
    )
    parser.add_argument(
        "--write-reference",
        action="store_true",
        help=(
            "reproduce only: write the reference log instead of comparing "
            "with it. Refused unless the git tree is clean."
        ),
    )
    args = parser.parse_args()
    RUNS_DIR = args.runs_dir

    if args.action == "reproduce" and args.ticker:
        parser.error("reproduce runs the configured ticker; --ticker isn't allowed")
    if args.write_reference and args.action != "reproduce":
        parser.error("--write-reference is for the reproduce verb only")

    if args.ticker:
        config = load_config("classification", overrides={"ticker": args.ticker})

    if args.action == "collect-news":
        api_key = check_api_keys()
        step_1_collect_news(api_key)

    elif args.action == "analyze-sentiment":
        step_2_analyze_sentiment(check=args.check)

    elif args.action == "train-models":
        step_3_train_models()

    elif args.action == "run-all":
        # No collect-news here since P2: the inputs are the FNSPID slice.
        print_header("Running Full Pipeline")
        step_2_analyze_sentiment()
        step_3_train_models()

    elif args.action == "regression-predict":
        run_regression_predict()

    elif args.action == "regression-test":
        run_regression_test()

    elif args.action == "regression-ensemble":
        run_regression_ensemble()

    elif args.action == "reproduce":
        run_reproduce(write_reference=args.write_reference)

    print("\n" + "=" * 70)
    print("PIPELINE FINISHED".center(70, "="))
    print("=" * 70)