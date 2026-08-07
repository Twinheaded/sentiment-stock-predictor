"""
COS30018: Sentiment-Based Stock Price Movement Prediction
Main execution pipeline.

This script consolidates the entire workflow as required by the PDF:
1.  Data Collection: Fetches news articles.
2.  Sentiment Analysis: Analyzes news and aggregates daily scores.
3.  Modeling & Evaluation: Combines sentiment with stock data,
    trains a baseline model (no sentiment) and an enhanced model
    (with sentiment), and compares them.

Usage:
    - To run the full pipeline:
      python main.py run-all

    - To run individual steps:
      python main.py collect-news
      python main.py analyze-sentiment
      python main.py train-models
"""

import argparse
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
from src.sentiment.collector import SentimentDataCollector
from src.sentiment.analyzer import SentimentAnalyzer
from src.features.engineering import (
    StockFeatureEngineer,
    load_and_merge_data,
)
from src.models.classification import StockClassifier

from dotenv import load_dotenv

# Load credentials from a local .env file if present (see .env.example).
# No-op when .env is absent, so offline steps need no credentials at all.
load_dotenv()

config = load_config("classification")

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

def step_2_analyze_sentiment():
    """
    (PDF: Sentiment Analysis)
    Analyzes collected news with VADER, TextBlob, and FinBERT (if enabled).
    Aggregates sentiment scores to a daily level.
    """
    print_header("Step 2: Sentiment Analysis")
    if not check_file_exists(config.RAW_NEWS_FILE, "collect-news"):
        sys.exit(1)

    news_df = pd.read_csv(config.RAW_NEWS_FILE, parse_dates=["date"])
    print(f"Loaded {len(news_df)} articles.")

    # Initialize analyzer, including advanced FinBERT model
    analyzer = SentimentAnalyzer(enable_finbert=config.ENABLE_FINBERT)
    tools = [t for t, loaded in analyzer.tools_loaded.items() if loaded]
    print(f"Using sentiment tools: {', '.join(tools)}")

    news_with_sentiment = analyzer.analyze_dataframe(
        news_df, text_column="title", summary_column="summary"
    )

    daily_sentiment = analyzer.aggregate_multi_tool_sentiment(
        news_with_sentiment
    )

    daily_sentiment.to_csv(config.DAILY_SENTIMENT_FILE, index=False)
    print(
        f"✓ Saved {len(daily_sentiment)} days of aggregated sentiment to {config.DAILY_SENTIMENT_FILE}"
    )


# --- Pipeline Step 3: Modeling & Evaluation ---

def step_3_train_models():
    """
    (PDF: Feature Engineering, Modelling, Evaluation)
    Trains and evaluates the baseline and enhanced classification models.
    """
    print_header("Step 3: Feature Engineering & Modeling")
    if not check_file_exists(config.DAILY_SENTIMENT_FILE, "analyze-sentiment"):
        sys.exit(1)

    # 1. Load and Merge Data
    os.makedirs(config.STOCK_CACHE_DIR, exist_ok=True)
    print("Loading and merging stock data with sentiment data...")
    merged_df = load_and_merge_data(
        stock_ticker=config.TICKER,
        start_date=config.START_DATE,
        end_date=config.END_DATE,
        stock_cache_file=config.STOCK_DATA_FILE,
        sentiment_file=config.DAILY_SENTIMENT_FILE,
    )
    print(f"✓ Created merged dataset with {len(merged_df)} samples.")

    # 2. Feature Engineering
    print("Engineering features (technical + sentiment)...")
    engineer = StockFeatureEngineer(
        prediction_horizon=config.PREDICTION_HORIZON
    )
    data = engineer.prepare_modeling_data(
        merged_df,
        test_size=config.TEST_SIZE,
        validation_size=config.VALIDATION_SIZE,
        scale=True,
    )
    print(f"✓ Feature engineering complete.")
    print(f"  Train/Val/Test split: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}")
    
    if len(data['X_train']) < 10 or len(data['X_test']) < 2:
        print(f"✗ Error: Not enough data to train and test a model.")
        print(f"  - Final clean dataset size: {len(data['X_train']) + len(data['X_val']) + len(data['X_test'])} samples")
        print(f"  - Training samples: {len(data['X_train'])}")
        print(f"  - Test samples: {len(data['X_test'])}")
        print("\nThis is likely because the data source provided too few news articles.")
        print("Try a different stock ticker or a much longer date range.")
        sys.exit(1)

    # 3. Train Baseline Model (No Sentiment)
    print_header("Training Baseline Model (No Sentiment)")
    sentiment_features = [
        f for f in data["feature_names"]
        if any(s in f.lower() for s in config.SENTIMENT_KEYWORDS)
    ]
    print(f"Removing {len(sentiment_features)} sentiment-related features...")
    baseline_features = [
        f for f in data["feature_names"] if f not in sentiment_features
    ]
    baseline_indices = [
        i for i, f in enumerate(data["feature_names"]) if f in baseline_features
    ]

    X_train_base = data["X_train"][:, baseline_indices]
    X_val_base = data["X_val"][:, baseline_indices]
    X_test_base = data["X_test"][:, baseline_indices]

    baseline_model = StockClassifier(model_type=config.MODEL_TYPE)
    baseline_model.create_model(handle_imbalance=True, **config.MODEL_PARAMS)
    baseline_model.train(
        X_train_base, data["y_train"], X_val_base, data["y_val"]
    )
    baseline_metrics = baseline_model.evaluate(
        X_test_base, data["y_test"], set_name="Baseline Test"
    )

    # 4. Train Enhanced Model (With Sentiment)
    print_header("Training Enhanced Model (With Sentiment)")
    enhanced_model = StockClassifier(model_type=config.MODEL_TYPE)
    enhanced_model.create_model(handle_imbalance=True, **config.MODEL_PARAMS)
    enhanced_model.train(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"]
    )
    enhanced_metrics = enhanced_model.evaluate(
        data["X_test"], data["y_test"], set_name="Enhanced Test"
    )

    # 5. Evaluation & Comparison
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
    print(f"F1 Score Improvement:   {f1_diff:+.4f}")
    print(f"ROC AUC Improvement:  {auc_diff:+.4f}")

    if f1_diff > 0.01:
        print("\n✓ Conclusion: Sentiment features significantly IMPROVED performance.")
    else:
        print("\n⚠️ Conclusion: Sentiment features did not show significant improvement.")
    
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

def run_regression_predict():
    """Train the DL model, then plot backtest + future forecast."""
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    from src.data.loader import load_and_process_data
    from src.evaluation.visualization import plot_backtest_and_forecast
    from src.models.regression import create_dl_model

    reg_config = load_config("regression")

    print("--- Running Future Prediction ---")
    data = load_and_process_data(
        reg_config.TICKER,
        reg_config.START_DATE,
        reg_config.END_DATE,
        n_steps=reg_config.N_STEPS,
        feature_columns=reg_config.FEATURE_COLUMNS,
        lookup_step=reg_config.LOOKUP_STEP,
        shuffle=reg_config.SHUFFLE,
        split_by_date=reg_config.SPLIT_BY_DATE
    )

    if not reg_config.SPLIT_BY_DATE:
        print("Warning: Running prediction/backtest plot with SPLIT_BY_DATE=False. Backtest plot dates might not be sequential if SHUFFLE=True.")

    n_features = data["X_train"].shape[2]
    model = create_dl_model(
        n_layers=reg_config.N_LAYERS,
        layer_size=reg_config.LAYER_SIZE,
        layer_type=reg_config.LAYER_TYPE,
        input_shape=(data["X_train"].shape[1], n_features),
        output_sequence_length=reg_config.LOOKUP_STEP,
        learning_rate=reg_config.LEARNING_RATE,
        dropout_rate=reg_config.DROPOUT_RATE
    )

    callbacks = []
    if reg_config.EARLY_STOPPING:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=reg_config.PATIENCE, restore_best_weights=True))
    callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3, verbose=1, min_lr=1e-7))

    model.fit(
        data["X_train"], data["y_train"],
        batch_size=reg_config.BATCH_SIZE,
        epochs=reg_config.EPOCHS,
        validation_data=(data["X_test"], data["y_test"]),
        callbacks=callbacks,
        shuffle=reg_config.SHUFFLE
    )
    plot_backtest_and_forecast(model, data, reg_config)


def run_regression_test():
    """Run the hyperparameter experiment sweep."""
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    from src.data.loader import load_and_process_data
    from src.models.regression import create_dl_model

    reg_config = load_config("regression")

    print("--- Running Model Tester ---")

    data = load_and_process_data(
        reg_config.TICKER,
        reg_config.START_DATE,
        reg_config.END_DATE,
        n_steps=reg_config.N_STEPS,
        feature_columns=reg_config.FEATURE_COLUMNS,
        lookup_step=reg_config.LOOKUP_STEP,
        shuffle=reg_config.SHUFFLE,
        split_by_date=reg_config.SPLIT_BY_DATE
    )
    n_features = data["X_train"].shape[2]
    results = []

    callbacks = []
    if reg_config.EARLY_STOPPING:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=reg_config.PATIENCE, restore_best_weights=True))
    if reg_config.LEARNING_RATE > 1e-6:  # Add Plateau only if LR is not already super small
        callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3, verbose=1, min_lr=1e-7))

    for exp_config in reg_config.EXPERIMENTS:
        print(f"--- Running Experiment: {exp_config['name']} ---")
        model = create_dl_model(
            n_layers=exp_config["n_layers"],
            layer_size=exp_config["layer_size"],
            layer_type=exp_config["layer_type"],
            input_shape=(reg_config.N_STEPS, n_features),
            output_sequence_length=reg_config.LOOKUP_STEP,
            learning_rate=reg_config.LEARNING_RATE,
            dropout_rate=reg_config.DROPOUT_RATE
        )
        history = model.fit(
            data["X_train"], data["y_train"],
            batch_size=exp_config["batch_size"],
            epochs=exp_config["epochs"],
            validation_data=(data["X_test"], data["y_test"]),
            callbacks=callbacks,
            shuffle=reg_config.SHUFFLE,
            verbose=0
        )
        final_val_loss = history.history['val_loss'][-1]
        final_val_mae = history.history['val_mae'][-1]
        final_val_rmse = history.history['val_rmse'][-1]
        print(f"Final Validation Loss: {final_val_loss:.4f}")
        print(f"Final Validation MAE: {final_val_mae:.4f}")
        print(f"Final Validation RMSE: {final_val_rmse:.4f}")
        results.append({
            "name": exp_config['name'],
            "validation_loss": final_val_loss,
            "validation_mae": final_val_mae,
            "validation_rmse": final_val_rmse
        })
    print("\n--- Experiment Results ---")
    results_df = pd.DataFrame(results, columns=['name', 'validation_loss', 'validation_mae', 'validation_rmse'])
    results_df = results_df.sort_values(by="validation_loss")
    print(results_df)


def run_regression_ensemble():
    """Train the DL + SARIMA ensemble and plot the comparison."""
    from src.models.ensemble import run_ensemble_prediction

    run_ensemble_prediction()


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
        ],
        help="The pipeline step to run.",
    )
    args = parser.parse_args()

    if args.action == "collect-news":
        api_key = check_api_keys()
        step_1_collect_news(api_key)

    elif args.action == "analyze-sentiment":
        step_2_analyze_sentiment()

    elif args.action == "train-models":
        step_3_train_models()

    elif args.action == "run-all":
        print_header("Running Full Pipeline")
        api_key = check_api_keys()
        step_1_collect_news(api_key)
        step_2_analyze_sentiment()
        step_3_train_models()

    elif args.action == "regression-predict":
        run_regression_predict()

    elif args.action == "regression-test":
        run_regression_test()

    elif args.action == "regression-ensemble":
        run_regression_ensemble()

    print("\n" + "=" * 70)
    print("PIPELINE FINISHED".center(70, "="))
    print("=" * 70)