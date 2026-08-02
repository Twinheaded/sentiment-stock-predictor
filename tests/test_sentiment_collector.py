"""Unit tests for the sentiment data collector.

These exercise the pure-logic helpers only (no network, no API calls):
timestamp parsing, daily aggregation, and merge-with-stock-data.

Written as plain pytest: bare ``assert`` statements, no failure-swallowing
try/except, every test returns ``None``.
"""
import pandas as pd

from sentiment_data_collector import SentimentDataCollector


def test_collector_initialization():
    collector = SentimentDataCollector("TEST.AX")
    assert collector.ticker == "TEST.AX"
    assert collector.cache_dir  # a cache directory is configured


def test_parse_alphavantage_time():
    collector = SentimentDataCollector("TEST.AX")
    assert collector._parse_alphavantage_time("20230115T120000") == "2023-01-15"
    assert collector._parse_alphavantage_time("20221231T235959") == "2022-12-31"
    assert collector._parse_alphavantage_time("") == ""
    assert collector._parse_alphavantage_time("invalid") == ""


def test_aggregate_daily_sentiment():
    collector = SentimentDataCollector("TEST.AX")
    mock_news = pd.DataFrame({
        "date": ["2023-01-15", "2023-01-15", "2023-01-15",
                 "2023-01-16", "2023-01-16",
                 "2023-01-17"],
        "title": ["News 1", "News 2", "News 3", "News 4", "News 5", "News 6"],
        "sentiment_score": [0.5, 0.3, 0.7, -0.2, 0.1, 0.4],
    })

    daily = collector.aggregate_daily_sentiment(mock_news)

    assert len(daily) == 3, "should aggregate to 3 distinct days"
    assert "sentiment_mean" in daily.columns
    assert "news_volume" in daily.columns

    day1 = daily[daily["date"] == "2023-01-15"].iloc[0]
    assert abs(day1["sentiment_mean"] - (0.5 + 0.3 + 0.7) / 3) < 1e-9
    assert day1["news_volume"] == 3


def test_merge_with_stock_data():
    collector = SentimentDataCollector("TEST.AX")
    dates = pd.date_range(start="2023-01-15", end="2023-01-20", freq="D")
    stock_df = pd.DataFrame({
        "Date": dates,
        "Open": [100, 101, 102, 103, 104, 105],
        "Close": [101, 102, 103, 104, 105, 106],
    })
    sentiment_df = pd.DataFrame({
        "date": pd.to_datetime(["2023-01-15", "2023-01-16", "2023-01-18"]),
        "sentiment_mean": [0.5, 0.3, 0.7],
        "sentiment_std": [0.1, 0.2, 0.15],
        "sentiment_min": [0.3, 0.1, 0.5],
        "sentiment_max": [0.7, 0.5, 0.9],
        "news_volume": [3, 2, 4],
        "sentiment_ma3": [0.5, 0.4, 0.6],
        "sentiment_ma7": [0.5, 0.45, 0.55],
    })

    merged = collector.merge_with_stock_data(stock_df, sentiment_df)

    assert len(merged) == len(stock_df), "merge must keep every stock trading day"
    assert "sentiment_mean" in merged.columns
    assert "Close" in merged.columns
    assert not merged["sentiment_mean"].isna().all(), "sentiment must be filled in"
