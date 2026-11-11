"""The scoring step: FNSPID titles -> FinBERT scores -> daily file (P2, PHI-172).

Reads one ticker's news and price files from the FNSPID slice and writes:

  * the per-article score file (gitignored: it holds article titles)
  * the daily score file (committed: one row per trading day, numbers only)

With ``check=True`` nothing is written. The titles are scored again and
compared with the per-article file already on disk, which is how the
repeatability of scoring is measured.
"""
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engineering import load_fnspid_prices
from src.sentiment.daily import (
    DATE_COLUMN,
    TITLE_COLUMN,
    build_daily_scores,
    prepare_articles,
    summarise_articles,
)

SCORE_COLUMNS = ["finbert_positive", "finbert_negative", "finbert_neutral",
                 "finbert_score"]
ARTICLE_COLUMNS = ["row", "article_date", "title", "is_repeat", "names_company",
                   "trading_day"] + SCORE_COLUMNS

# The daily file is written to 6 decimal places, so tiny floating-point
# differences between machines can't change a committed file.
DAILY_FLOAT_FORMAT = "%.6f"


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _keywords_for(cfg):
    try:
        entry = cfg.COMPANY_KEYWORDS[cfg.TICKER]
    except KeyError:
        raise KeyError(
            f"configs/config.yaml has no company_keywords entry for "
            f"{cfg.TICKER}. Add one before scoring this ticker.") from None
    return list(entry.get("phrases", [])), list(entry.get("symbols", []))


def read_news_titles(news_file):
    """Read only the date and title of each FNSPID news row, as text."""
    return pd.read_csv(
        news_file,
        usecols=[DATE_COLUMN, TITLE_COLUMN],
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        encoding_errors="replace",
    )


def write_daily_file(daily, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(path, index=False, float_format=DAILY_FLOAT_FORMAT,
                 lineterminator="\n", encoding="utf-8")


def score_ticker(cfg, check=False):
    """Score one ticker's titles. Returns a dict of counts and timings."""
    from src.sentiment.analyzer import SentimentAnalyzer

    started = time.perf_counter()
    for needed in (cfg.NEWS_FILE, cfg.PRICE_FILE):
        if not os.path.exists(needed):
            raise FileNotFoundError(
                f"{needed} not found. Build the FNSPID slice first "
                "(see data/README.md).")

    news = read_news_titles(cfg.NEWS_FILE)
    print(f"Loaded {len(news)} {cfg.TICKER} news rows from {cfg.NEWS_FILE}")
    calendar = load_fnspid_prices(cfg.PRICE_FILE)["Date"]
    phrases, symbols = _keywords_for(cfg)

    articles = prepare_articles(news, calendar, phrases, symbols)
    empty_titles = int((articles["title"] == "").sum())
    if empty_titles:
        raise ValueError(f"{empty_titles} rows have an empty title")

    print(f"Loading FinBERT ({cfg.FINBERT_MODEL}) from the local cache...")
    analyzer = SentimentAnalyzer(cfg.FINBERT_MODEL)
    print(f"Scoring {len(articles)} titles...")
    scores, scoring_stats = analyzer.score_titles(articles["title"])
    articles = pd.concat([articles, scores], axis=1)[ARTICLE_COLUMNS]

    daily = build_daily_scores(
        articles, calendar, cfg.START_DATE, cfg.END_DATE)
    summary = summarise_articles(articles, daily, cfg.START_DATE, cfg.END_DATE)

    result = {
        "ticker": cfg.TICKER,
        "period": [cfg.START_DATE, cfg.END_DATE],
        "news_file_sha256": sha256_file(cfg.NEWS_FILE),
        "price_file_sha256": sha256_file(cfg.PRICE_FILE),
        "company_keywords": {"phrases": phrases, "symbols": symbols},
        "scoring": scoring_stats,
        "articles": summary,
    }

    if check:
        result["repeat_check"] = _compare_with_saved(cfg, articles, daily)
    else:
        Path(cfg.ARTICLE_SCORES_FILE).parent.mkdir(parents=True, exist_ok=True)
        articles.to_csv(cfg.ARTICLE_SCORES_FILE, index=False,
                        lineterminator="\n", encoding="utf-8")
        write_daily_file(daily, cfg.DAILY_SENTIMENT_FILE)
        result["daily_file_sha256"] = sha256_file(cfg.DAILY_SENTIMENT_FILE)
        print(f"✓ Saved {len(articles)} article scores to "
              f"{cfg.ARTICLE_SCORES_FILE} (gitignored)")
        print(f"✓ Saved {len(daily)} trading days to {cfg.DAILY_SENTIMENT_FILE}")

    result["total_seconds"] = round(time.perf_counter() - started, 2)
    return result


def _compare_with_saved(cfg, articles, daily):
    """Compare a fresh scoring run with the files written by an earlier one."""
    if not os.path.exists(cfg.ARTICLE_SCORES_FILE):
        raise FileNotFoundError(
            f"{cfg.ARTICLE_SCORES_FILE} not found. Run analyze-sentiment "
            "without --check first.")
    # round_trip: pandas' default float parser can be one unit in the last
    # place off the value that was written, which would show up here as a
    # 1e-16 "difference" on most rows that scoring never produced.
    saved = pd.read_csv(cfg.ARTICLE_SCORES_FILE, keep_default_na=False,
                        dtype={"title": str}, float_precision="round_trip")
    if len(saved) != len(articles):
        raise ValueError(
            f"saved file has {len(saved)} rows, this run has {len(articles)}")

    same_titles = bool((saved["title"].to_numpy()
                        == articles["title"].to_numpy()).all())
    delta = np.abs(saved[SCORE_COLUMNS].to_numpy(dtype="float64")
                   - articles[SCORE_COLUMNS].to_numpy(dtype="float64"))

    # The daily file as this run would write it, byte for byte.
    scratch = Path(str(cfg.ARTICLE_SCORES_FILE) + ".daily-check.tmp")
    try:
        write_daily_file(daily, scratch)
        daily_identical = (scratch.read_bytes()
                           == Path(cfg.DAILY_SENTIMENT_FILE).read_bytes())
    finally:
        if scratch.exists():
            scratch.unlink()

    outcome = {
        "rows_compared": int(len(saved)),
        "titles_identical": same_titles,
        "max_abs_score_difference": float(delta.max()),
        "rows_with_any_difference": int((delta.max(axis=1) > 0).sum()),
        "scores_identical": bool(delta.max() == 0.0),
        "daily_file_identical": bool(daily_identical),
    }
    print("Repeat check against the saved scores:")
    for key, value in outcome.items():
        print(f"  {key}: {value}")
    return outcome
