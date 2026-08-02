"""
Configuration file for Sentiment-Based Classification
"""
import os

from src.config.paths import NEWS_CACHE_DIR, STOCK_CACHE_DIR

# --- General Settings ---
TICKER = "IBM"
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

# --- File Paths ---
# STOCK_CACHE_DIR / NEWS_CACHE_DIR are repo-root-anchored (see config.paths),
# so these resolve identically regardless of the working directory.

STOCK_DATA_FILE = os.path.join(
    STOCK_CACHE_DIR, f"{TICKER}_{START_DATE}_{END_DATE}.csv"
)
RAW_NEWS_FILE = os.path.join(
    NEWS_CACHE_DIR, f"raw_news_{TICKER}_{START_DATE}_{END_DATE}.csv"
)
DAILY_SENTIMENT_FILE = os.path.join(
    NEWS_CACHE_DIR, f"daily_sentiment_{TICKER}_{START_DATE}_{END_DATE}.csv"
)

# --- Sentiment Analysis Settings ---
# Enable FinBERT, a domain-specific sentiment model.
# Set to False for faster analysis, True for better accuracy.
ENABLE_FINBERT = True

# --- Feature Engineering Settings ---
# Predict if the price will rise (1) or fall (0) N days from now.
PREDICTION_HORIZON = 1  # 1 = predict next trading day

# Keywords to identify sentiment features for baseline comparison
SENTIMENT_KEYWORDS = [
    "sentiment",
    "vader",
    "textblob",
    "finbert",
    "news_volume",
]

# --- Modeling Settings ---
MODEL_TYPE = "random_forest"  # 'random_forest', 'xgboost', or 'logistic'

MODEL_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_leaf": 5,
}

# --- Data Split Settings ---
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1  # % of the training set