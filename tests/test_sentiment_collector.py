"""Unit tests for the sentiment data collector.

These exercise the pure-logic helpers only (no network, no API calls):
collector construction and Alpha Vantage timestamp parsing.

Written as plain pytest: bare ``assert`` statements, no failure-swallowing
try/except, every test returns ``None``.
"""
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
