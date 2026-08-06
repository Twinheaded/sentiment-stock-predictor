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
import warnings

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

warnings.filterwarnings("ignore")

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


# --- Main Execution ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Task C.7: Sentiment-Based Stock Prediction Pipeline"
    )
    parser.add_argument(
        "action",
        choices=[
            "collect-news",
            "analyze-sentiment",
            "train-models",
            "run-all",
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

    print("\n" + "=" * 70)
    print("PIPELINE FINISHED".center(70, "="))
    print("=" * 70)