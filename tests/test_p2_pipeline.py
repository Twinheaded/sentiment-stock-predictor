"""Tests for the P2 rules (PHI-172): FinBERT-only sentiment on the FNSPID slice.

Written before the code they test. Everything here runs on small made-up
data: no FNSPID file, no network. One test loads FinBERT from the local
Hugging Face cache and is skipped when the model isn't cached.

The rules under test:

  * the day rule: an article feeds the first trading day AFTER its date
  * the same title on the same date counts once
  * both targets, and no made-up label on any row (NEW-01)
  * the daily file's shape
  * price features for day T use nothing later than the previous close
  * a lag that lands on a no-news day is 0 with a count of 0
  * the feature list
  * the paired interval and the verdict rule
"""
import inspect

import numpy as np
import pandas as pd
import pytest

from src.config.loader import load_config
from src.evaluation.comparison import (
    apply_verdict_rule,
    majority_guess_accuracy,
    paired_accuracy_interval,
)
from src.features.engineering import (
    StockFeatureEngineer,
    load_and_merge_data,
    load_fnspid_prices,
)
from src.sentiment import analyzer as analyzer_module
from src.sentiment.daily import (
    DAILY_COLUMNS,
    build_daily_scores,
    flag_repeats,
    names_company,
    next_trading_day,
    parse_article_dates,
    prepare_articles,
)

# --- a small trading calendar ------------------------------------------------
# Two weeks of weekdays with one holiday: Thursday 2023-11-23 (US Thanksgiving).
#   Mon 20, Tue 21, Wed 22, [Thu 23 closed], Fri 24, Mon 27, Tue 28, Wed 29
CALENDAR = pd.to_datetime([
    "2023-11-20", "2023-11-21", "2023-11-22", "2023-11-24",
    "2023-11-27", "2023-11-28", "2023-11-29",
])


def _day(text):
    return pd.Timestamp(text)


def _map(*article_dates):
    dates = pd.Series(pd.to_datetime(list(article_dates)))
    return list(next_trading_day(dates, CALENDAR))


# --- the day rule ------------------------------------------------------------

def test_article_dates_keep_the_date_and_drop_the_time():
    raw = pd.Series([
        "2023-12-16 00:00:00 UTC", "2023-12-16 23:02:00 UTC", "not a date", "",
    ])
    parsed = parse_article_dates(raw)
    assert parsed[0] == _day("2023-12-16")
    assert parsed[1] == _day("2023-12-16")
    assert pd.isna(parsed[2])
    assert pd.isna(parsed[3])


def test_weekday_article_feeds_the_next_trading_day_not_its_own():
    # Monday's article is "dated on or after the previous trading day (Mon)
    # and before T" only for T = Tuesday.
    assert _map("2023-11-20") == [_day("2023-11-21")]


def test_friday_and_weekend_articles_feed_monday():
    assert _map("2023-11-24", "2023-11-25", "2023-11-26") == [
        _day("2023-11-27")] * 3


def test_holiday_articles_feed_the_day_after_the_holiday():
    # Wednesday (the day before the holiday) and the holiday itself both feed
    # Friday, the next day the market is open.
    assert _map("2023-11-22", "2023-11-23") == [_day("2023-11-24")] * 2


def test_article_before_the_calendar_feeds_its_first_day():
    assert _map("2023-11-18") == [_day("2023-11-20")]


def test_article_on_or_after_the_last_trading_day_feeds_nothing():
    mapped = _map("2023-11-29", "2023-12-05")
    assert all(pd.isna(m) for m in mapped)


def test_every_article_lands_strictly_after_its_own_date():
    dates = pd.Series(pd.date_range("2023-11-15", "2023-11-28", freq="D"))
    mapped = next_trading_day(dates, CALENDAR)
    assert (mapped > dates).all()
    # ... and on the FIRST such trading day: nothing open lies in between.
    for article_date, trading_day in zip(dates, mapped):
        between = CALENDAR[(CALENDAR > article_date) & (CALENDAR < trading_day)]
        assert len(between) == 0


# --- repeats -----------------------------------------------------------------

def test_same_title_on_the_same_date_counts_once():
    dates = pd.Series(pd.to_datetime(
        ["2023-11-20", "2023-11-20", "2023-11-20", "2023-11-21"]))
    titles = pd.Series([
        "Coca-Cola raises outlook",
        "Coca-Cola raises outlook ",     # same after trimming spaces
        "Something else",
        "Coca-Cola raises outlook",      # same title, DIFFERENT date: kept
    ])
    assert list(flag_repeats(dates, titles)) == [False, True, False, False]


# --- company-naming titles ---------------------------------------------------

def test_names_company_uses_whole_words():
    titles = pd.Series([
        "Coca-Cola beats estimates",
        "Why coke is it",
        "3 Dividend Stocks: KO, PEP and MCD",
        "Top consumer staples to buy now",
        "Kohl's (KSS) shares fall",          # 'KO' is not a whole word here
        "Knockout quarter for Pepsi, a ko for rivals",  # lower-case 'ko'
    ])
    found = names_company(
        titles, phrases=["coca-cola", "coca cola", "coke"], symbols=["KO"])
    assert list(found) == [True, True, True, False, False, False]


# --- the daily file ----------------------------------------------------------

def _news_frame():
    """Made-up FNSPID-shaped news rows (only the columns the code reads)."""
    rows = [
        # date, title, score
        ("2023-11-17 00:00:00 UTC", "Coke weekend preview", 0.50),      # Fri -> Mon 20
        ("2023-11-18 00:00:00 UTC", "Market wrap", -0.10),              # Sat -> Mon 20
        ("2023-11-20 00:00:00 UTC", "Coca-Cola raises outlook", 0.80),  # Mon -> Tue 21
        ("2023-11-20 00:00:00 UTC", "Coca-Cola raises outlook", 0.80),  # repeat
        ("2023-11-20 00:00:00 UTC", "Stocks to watch", 0.20),           # Mon -> Tue 21
        ("2023-11-22 00:00:00 UTC", "Pre-holiday movers", -0.40),       # Wed -> Fri 24
        ("2023-11-23 00:00:00 UTC", "KO declares dividend", 0.60),      # holiday -> Fri 24
        ("2023-11-29 00:00:00 UTC", "Too late to use", 0.90),           # last day -> none
    ]
    news = pd.DataFrame(rows, columns=["Date", "Article_title", "finbert_score"])
    return news


def _daily():
    news = _news_frame()
    articles = prepare_articles(
        news, CALENDAR, phrases=["coca-cola", "coca cola", "coke"], symbols=["KO"])
    articles["finbert_score"] = news["finbert_score"].values
    daily = build_daily_scores(
        articles, CALENDAR, start_date="2023-11-20", end_date="2023-11-28")
    return articles, daily


def test_daily_file_has_one_row_per_trading_day_and_no_text():
    _, daily = _daily()
    assert list(daily.columns) == DAILY_COLUMNS
    assert DAILY_COLUMNS == [
        "date", "article_count", "sentiment_score",
        "company_article_count", "company_sentiment_score",
    ]
    # every trading day in the period, in order, once each (the 29th is outside)
    assert list(daily["date"]) == [
        "2023-11-20", "2023-11-21", "2023-11-22", "2023-11-24",
        "2023-11-27", "2023-11-28",
    ]
    # no text column of any kind
    for column in daily.columns.drop("date"):
        assert pd.api.types.is_numeric_dtype(daily[column]), column


def test_daily_counts_and_means_follow_the_rules():
    _, daily = _daily()
    by_day = daily.set_index("date")

    # Mon 20: Friday's and Saturday's articles
    assert by_day.loc["2023-11-20", "article_count"] == 2
    assert by_day.loc["2023-11-20", "sentiment_score"] == pytest.approx(0.20)
    assert by_day.loc["2023-11-20", "company_article_count"] == 1
    assert by_day.loc["2023-11-20", "company_sentiment_score"] == pytest.approx(0.50)

    # Tue 21: Monday's articles, the repeat counted once
    assert by_day.loc["2023-11-21", "article_count"] == 2
    assert by_day.loc["2023-11-21", "sentiment_score"] == pytest.approx(0.50)

    # Wed 22: nothing dated Tuesday -> a row with count 0 and an empty score
    assert by_day.loc["2023-11-22", "article_count"] == 0
    assert pd.isna(by_day.loc["2023-11-22", "sentiment_score"])
    assert by_day.loc["2023-11-22", "company_article_count"] == 0
    assert pd.isna(by_day.loc["2023-11-22", "company_sentiment_score"])

    # Fri 24: Wednesday's article and the holiday's
    assert by_day.loc["2023-11-24", "article_count"] == 2
    assert by_day.loc["2023-11-24", "sentiment_score"] == pytest.approx(0.10)
    assert by_day.loc["2023-11-24", "company_article_count"] == 1

    # nothing is counted twice and nothing is lost: 8 rows = 6 counted
    # + 1 repeat + 1 with no trading day to feed
    articles, _ = _daily()
    assert int(daily["article_count"].sum()) == 6
    assert int(articles["is_repeat"].sum()) == 1
    assert int(articles["trading_day"].isna().sum()) == 1


# --- prices ------------------------------------------------------------------

def _price_frame(n_days=60, seed=7):
    """A made-up price history on business days, oldest first."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    close = 50 + np.cumsum(rng.normal(0, 0.5, n_days))
    open_ = close + rng.normal(0, 0.3, n_days)
    frame = pd.DataFrame({
        "Date": dates,
        "Open": open_,
        "High": np.maximum(open_, close) + 0.2,
        "Low": np.minimum(open_, close) - 0.2,
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n_days).astype(float),
    })
    return frame


def _merged_frame(n_days=60, no_news_positions=(20, 21, 30)):
    """Prices plus a daily score for every day, with a few no-news days."""
    frame = _price_frame(n_days)
    rng = np.random.default_rng(11)
    frame["sentiment_score"] = rng.uniform(-1, 1, n_days)
    frame["news_count"] = rng.integers(1, 6, n_days)
    for position in no_news_positions:
        frame.loc[position, "sentiment_score"] = np.nan
        frame.loc[position, "news_count"] = 0
    return frame


def test_price_loader_reads_by_name_and_sorts_oldest_first(tmp_path):
    # FNSPID layout: newest first, lower-case names, column order varies.
    path = tmp_path / "KO.csv"
    path.write_text(
        "date,volume,open,high,low,close,adj close\n"
        "2023-01-04,300.0,3.0,3.5,2.5,3.2,9.9\n"
        "2023-01-03,200.0,2.0,2.5,1.5,2.2,9.9\n"
        "2023-01-02,100.0,1.0,1.5,0.5,1.2,9.9\n",
        encoding="utf-8",
    )
    prices = load_fnspid_prices(path)
    assert list(prices.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]
    assert list(prices["Date"]) == list(pd.to_datetime(
        ["2023-01-02", "2023-01-03", "2023-01-04"]))
    assert list(prices["Open"]) == [1.0, 2.0, 3.0]
    assert list(prices["Volume"]) == [100.0, 200.0, 300.0]


def test_merge_keeps_every_trading_day_and_picks_the_article_filter(tmp_path):
    price_path = tmp_path / "KO.csv"
    price_path.write_text(
        "date,open,high,low,close,adj close,volume\n"
        "2023-01-05,4.0,4.5,3.5,4.2,0,400\n"
        "2023-01-04,3.0,3.5,2.5,3.2,0,300\n"
        "2023-01-03,2.0,2.5,1.5,2.2,0,200\n"
        "2022-12-30,1.0,1.5,0.5,1.2,0,100\n",
        encoding="utf-8",
    )
    daily_path = tmp_path / "daily_sentiment_KO.csv"
    daily_path.write_text(
        "date,article_count,sentiment_score,company_article_count,company_sentiment_score\n"
        "2023-01-03,2,0.5,1,0.9\n"
        "2023-01-04,0,,0,\n"
        "2023-01-05,3,-0.2,0,\n",
        encoding="utf-8",
    )
    merged = load_and_merge_data(
        price_file=price_path, sentiment_file=daily_path,
        start_date="2023-01-03", end_date="2023-01-05", article_filter="all")
    assert list(merged["Date"]) == list(pd.to_datetime(
        ["2023-01-03", "2023-01-04", "2023-01-05"]))      # 2022 row is outside
    assert list(merged["news_count"]) == [2, 0, 3]
    assert merged["sentiment_score"].iloc[0] == 0.5
    assert pd.isna(merged["sentiment_score"].iloc[1])

    company = load_and_merge_data(
        price_file=price_path, sentiment_file=daily_path,
        start_date="2023-01-03", end_date="2023-01-05", article_filter="company")
    assert list(company["news_count"]) == [1, 0, 0]
    assert company["sentiment_score"].iloc[0] == 0.9


def test_merge_refuses_a_daily_file_that_misses_a_trading_day(tmp_path):
    price_path = tmp_path / "KO.csv"
    price_path.write_text(
        "date,open,high,low,close,adj close,volume\n"
        "2023-01-04,3.0,3.5,2.5,3.2,0,300\n"
        "2023-01-03,2.0,2.5,1.5,2.2,0,200\n",
        encoding="utf-8",
    )
    daily_path = tmp_path / "daily_sentiment_KO.csv"
    daily_path.write_text(
        "date,article_count,sentiment_score,company_article_count,company_sentiment_score\n"
        "2023-01-03,2,0.5,1,0.9\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="analyze-sentiment"):
        load_and_merge_data(
            price_file=price_path, sentiment_file=daily_path,
            start_date="2023-01-03", end_date="2023-01-04")


# --- targets -----------------------------------------------------------------

def test_both_targets_exist_and_mean_what_they_say():
    frame = pd.DataFrame({
        "Date": pd.bdate_range("2023-01-02", periods=4),
        "Open":  [10.0, 11.0, 12.0, 12.0],
        "High":  [11.0, 12.0, 12.5, 12.5],
        "Low":   [9.0, 10.0, 11.0, 11.0],
        "Close": [10.5, 10.8, 11.5, 12.0],
        "Volume": [1.0, 1.0, 1.0, 1.0],
    })
    out = StockFeatureEngineer().add_targets(frame)

    # strict: close above the SAME day's open
    #   day 0: 10.5 > 10 up; day 1: 10.8 < 11 down; day 2: 11.5 < 12 down;
    #   day 3: 12.0 == 12.0 is not "above" -> down
    assert list(out["target_strict"]) == [1.0, 0.0, 0.0, 0.0]

    # loose: close above the PREVIOUS close; the first row has no previous
    # close, so it has no label at all
    assert pd.isna(out["target_loose"].iloc[0])
    assert list(out["target_loose"].iloc[1:]) == [1.0, 1.0, 1.0]


def test_last_row_has_a_real_label_and_no_row_gets_a_made_up_one():
    merged = _merged_frame()
    for target in ("strict", "loose"):
        engineer = StockFeatureEngineer(target=target)
        table, _, _ = engineer.build_feature_table(merged)

        # the last trading day is in the table with a label computed from its
        # own prices, not filled in
        last = merged.iloc[-1]
        assert table["Date"].iloc[-1] == last["Date"]
        if target == "strict":
            expected = float(last["Close"] > last["Open"])
        else:
            expected = float(last["Close"] > merged["Close"].iloc[-2])
        assert table["target"].iloc[-1] == expected

        # every label in the table equals the definition, row by row
        indexed = merged.set_index("Date")
        previous_close = indexed["Close"].shift(1)
        for _, row in table.iterrows():
            day = row["Date"]
            if target == "strict":
                want = float(indexed.loc[day, "Close"] > indexed.loc[day, "Open"])
            else:
                assert not pd.isna(previous_close.loc[day])
                want = float(indexed.loc[day, "Close"] > previous_close.loc[day])
            assert row["target"] == want


def test_loose_target_drops_the_first_day_instead_of_labelling_it():
    frame = _merged_frame()
    out = StockFeatureEngineer(target="loose").add_targets(frame)
    assert pd.isna(out["target_loose"].iloc[0])
    assert out["target_loose"].iloc[1:].notna().all()
    assert out["target_strict"].notna().all()


# --- features ----------------------------------------------------------------

BASELINE_FEATURES = [
    "prev_Open", "prev_High", "prev_Low", "prev_Close", "prev_Volume",
    "prev_Return", "prev_SMA_10", "prev_EMA_20", "prev_Volatility_10",
    "prev_Momentum_5", "prev_Price_SMA_Ratio", "prev_RSI_14",
    "prev_Return_lag_1", "prev_Return_lag_2", "prev_Return_lag_3",
    "prev_Volatility_10_lag_1", "prev_Volatility_10_lag_2",
    "prev_Volatility_10_lag_3",
]
SENTIMENT_FEATURES = [
    "sentiment_score", "news_count",
    "sentiment_score_lag_1", "sentiment_score_lag_2", "sentiment_score_lag_3",
    "news_count_lag_1", "news_count_lag_2", "news_count_lag_3",
    "sentiment_volatility", "sentiment_volume",
]


def test_feature_list_is_exactly_the_p2_list():
    engineer = StockFeatureEngineer()
    _, features, _ = engineer.build_feature_table(_merged_frame())
    assert features == BASELINE_FEATURES + SENTIMENT_FEATURES

    banned = ("ensemble", "vader", "textblob", "agreement", "_std", "_mean")
    for name in features:
        assert not any(word in name.lower() for word in banned), name


def test_config_keywords_split_the_features_into_baseline_and_sentiment():
    cfg = load_config("classification")
    engineer = StockFeatureEngineer()
    _, features, _ = engineer.build_feature_table(_merged_frame())
    sentiment = [f for f in features
                 if any(word in f.lower() for word in cfg.SENTIMENT_KEYWORDS)]
    baseline = [f for f in features if f not in sentiment]
    assert sentiment == SENTIMENT_FEATURES
    assert baseline == BASELINE_FEATURES


def test_only_days_with_news_are_modelled():
    merged = _merged_frame(no_news_positions=(20, 21, 30))
    table, _, counts = StockFeatureEngineer().build_feature_table(merged)
    no_news_days = set(merged.loc[[20, 21, 30], "Date"])
    assert not (set(table["Date"]) & no_news_days)
    assert (table["news_count"] > 0).all()
    assert counts["trading_days"] == 60
    assert counts["modelling_rows"] == len(table)
    assert counts["with_target"] - counts["with_price_features"] > 0  # warm-up
    assert counts["with_price_features"] - counts["modelling_rows"] == 3


def test_price_features_for_day_t_ignore_day_t_and_later():
    """Change day T's prices (and everything after): its features must not move."""
    merged = _merged_frame()
    engineer = StockFeatureEngineer()
    before, features, _ = engineer.build_feature_table(merged)

    position = 40
    day = merged.loc[position, "Date"]
    tampered = merged.copy()
    for column in ("Open", "High", "Low", "Close", "Volume"):
        tampered.loc[position:, column] = tampered.loc[position:, column] * 3.0
    after, _, _ = engineer.build_feature_table(tampered)

    row_before = before.set_index("Date").loc[day, features]
    row_after = after.set_index("Date").loc[day, features]
    pd.testing.assert_series_equal(row_before, row_after)

    # ... while the day before T does feed T: changing it moves T's features.
    tampered = merged.copy()
    tampered.loc[position - 1, "Close"] = tampered.loc[position - 1, "Close"] * 3.0
    moved, _, _ = engineer.build_feature_table(tampered)
    assert moved.set_index("Date").loc[day, "prev_Close"] == pytest.approx(
        merged.loc[position - 1, "Close"] * 3.0)


def test_prev_close_is_the_previous_trading_days_close():
    merged = _merged_frame()
    table, _, _ = StockFeatureEngineer().build_feature_table(merged)
    indexed = merged.set_index("Date")
    previous = indexed.shift(1)
    for _, row in table.iterrows():
        day = row["Date"]
        assert row["prev_Close"] == previous.loc[day, "Close"]
        assert row["prev_Volume"] == previous.loc[day, "Volume"]


def test_lags_count_trading_days_and_no_news_days_are_zero():
    merged = _merged_frame(no_news_positions=(20, 21, 30))
    table, _, _ = StockFeatureEngineer().build_feature_table(merged)
    by_day = table.set_index("Date")

    # day 22 has news; days 21 and 20 before it had none; day 19 had news
    day_22 = merged.loc[22, "Date"]
    assert by_day.loc[day_22, "sentiment_score_lag_1"] == 0.0
    assert by_day.loc[day_22, "news_count_lag_1"] == 0
    assert by_day.loc[day_22, "sentiment_score_lag_2"] == 0.0
    assert by_day.loc[day_22, "news_count_lag_2"] == 0
    assert by_day.loc[day_22, "sentiment_score_lag_3"] == pytest.approx(
        merged.loc[19, "sentiment_score"])
    assert by_day.loc[day_22, "news_count_lag_3"] == merged.loc[19, "news_count"]

    # an ordinary day: lag k is the score k trading days earlier
    day_40 = merged.loc[40, "Date"]
    for lag in (1, 2, 3):
        assert by_day.loc[day_40, f"sentiment_score_lag_{lag}"] == pytest.approx(
            merged.loc[40 - lag, "sentiment_score"])


def test_interactions_use_todays_score_and_yesterdays_prices():
    merged = _merged_frame()
    table, _, _ = StockFeatureEngineer().build_feature_table(merged)
    row = table.iloc[-1]
    assert row["sentiment_volatility"] == pytest.approx(
        row["sentiment_score"] * row["prev_Volatility_10"])
    assert row["sentiment_volume"] == pytest.approx(
        row["sentiment_score"] * np.log1p(row["prev_Volume"]))


def test_split_is_chronological_72_8_20_and_reports_its_dates():
    merged = _merged_frame(n_days=260, no_news_positions=())
    data = StockFeatureEngineer().prepare_modeling_data(
        merged, test_size=0.2, validation_size=0.1, scale=True,
        split_leftover="train")
    n = data["row_counts"]["modelling_rows"]
    n_test = int(n * 0.2)
    n_val = int((n - n_test) * 0.1)
    assert len(data["X_test"]) == n_test
    assert len(data["X_val"]) == n_val
    assert len(data["X_train"]) == n - n_test - n_val
    assert data["dates_train"].max() < data["dates_val"].min()
    assert data["dates_val"].max() < data["dates_test"].min()
    assert data["dates_test"].max() == merged["Date"].iloc[-1]
    assert len(data["dates_test"]) == len(data["y_test"])
    assert set(np.unique(data["y_test"])) <= {0, 1}


# --- FinBERT only ------------------------------------------------------------

def test_analyzer_module_is_finbert_only():
    # No import of the removed scorers (the docstring may still name them).
    import_lines = [
        line for line in inspect.getsource(analyzer_module).splitlines()
        if line.lstrip().startswith(("import ", "from "))
    ]
    for gone in ("vaderSentiment", "textblob", "nltk"):
        assert not any(gone in line for line in import_lines), gone
    for name in ("SentimentIntensityAnalyzer", "TextBlob"):
        assert not hasattr(analyzer_module, name)
    assert not hasattr(
        analyzer_module.SentimentAnalyzer, "aggregate_multi_tool_sentiment")
    assert not hasattr(analyzer_module.SentimentAnalyzer, "analyze_vader")
    assert not hasattr(analyzer_module.SentimentAnalyzer, "analyze_textblob")


def test_finbert_score_is_positive_minus_negative():
    probabilities = analyzer_module.scores_from_logits([[2.0, 0.5, 1.0]])
    row = probabilities[0]
    total = row["positive"] + row["negative"] + row["neutral"]
    assert total == pytest.approx(1.0)
    assert row["score"] == pytest.approx(row["positive"] - row["negative"])
    assert row["positive"] > row["neutral"] > row["negative"]


def test_finbert_scores_real_titles_the_same_way_twice():
    try:
        analyzer = analyzer_module.SentimentAnalyzer()
    except analyzer_module.FinbertNotCachedError:
        pytest.skip("ProsusAI/finbert is not in the local Hugging Face cache")
    good = "Company profit surges and beats all expectations"
    bad = "Company shares plunge after a massive loss and fraud probe"
    first = analyzer.analyze_finbert(good)
    second = analyzer.analyze_finbert(good)
    assert first == second
    assert first["score"] == first["positive"] - first["negative"]
    assert first["score"] > 0 > analyzer.analyze_finbert(bad)["score"]


# --- config ------------------------------------------------------------------

def test_classification_config_is_the_declared_headline():
    cfg = load_config("classification")
    assert cfg.TICKER == "KO"
    assert cfg.START_DATE == "2010-01-04"
    assert cfg.END_DATE == "2023-12-28"
    assert cfg.TARGET == "strict"
    assert cfg.ARTICLE_FILTER == "all"
    assert cfg.TEST_SIZE == 0.2 and cfg.VALIDATION_SIZE == 0.1
    assert cfg.MODEL_TYPE == "random_forest"
    # One block per model type since P3 (AUD-016); the forest's is unchanged.
    assert cfg.MODEL_PARAMS["random_forest"] == {
        "n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5}
    assert cfg.EXCLUDE_FEATURES == []


def test_regression_config_values_did_not_move():
    cfg = load_config("regression")
    assert cfg.TICKER == "IBM"
    assert cfg.START_DATE == "2020-01-01"
    assert cfg.END_DATE == "2023-12-31"


def test_config_overrides_rederive_the_paths():
    cfg = load_config("classification", overrides={"ticker": "NVDA"})
    assert cfg.TICKER == "NVDA"
    assert str(cfg.PRICE_FILE).replace("\\", "/").endswith(
        "data/raw/fnspid/prices/NVDA.csv")
    assert str(cfg.DAILY_SENTIMENT_FILE).replace("\\", "/").endswith(
        "data/processed/daily_sentiment_NVDA.csv")
    assert str(cfg.ARTICLE_SCORES_FILE).replace("\\", "/").endswith(
        "data/interim/finbert_scores/NVDA.csv")
    with pytest.raises(KeyError):
        load_config("classification", overrides={"no_such_key": 1})


# --- the interval and the verdict rule ----------------------------------------

def test_majority_guess_is_the_more_common_direction():
    assert majority_guess_accuracy(np.array([1, 1, 1, 0])) == 0.75
    assert majority_guess_accuracy(np.array([0, 0, 0, 1])) == 0.75


def test_paired_interval_is_repeatable_and_zero_for_identical_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    pred = rng.integers(0, 2, 200)
    same = paired_accuracy_interval(y, pred, pred, n_resamples=500, seed=42)
    assert same["difference"] == 0.0
    assert same["low"] == 0.0 and same["high"] == 0.0

    other = rng.integers(0, 2, 200)
    one = paired_accuracy_interval(y, pred, other, n_resamples=500, seed=42)
    two = paired_accuracy_interval(y, pred, other, n_resamples=500, seed=42)
    assert one == two
    assert one["low"] <= one["difference"] <= one["high"]
    assert one["difference"] == pytest.approx(
        (other == y).mean() - (pred == y).mean())


def test_paired_interval_sees_a_clear_improvement():
    y = np.array([1, 0] * 200)
    baseline = np.zeros(400, dtype=int)          # 50% right
    enhanced = y.copy()                          # 100% right
    result = paired_accuracy_interval(y, baseline, enhanced, n_resamples=500, seed=1)
    assert result["difference"] == pytest.approx(0.5)
    assert result["low"] > 0


def test_verdict_rule_needs_both_conditions():
    helps = "sentiment helps"
    nothing = "no measurable effect"
    # interval excludes zero AND enhanced beats the majority guess
    assert apply_verdict_rule(0.60, 0.55, 0.01, 0.09, 0.54) == helps
    # interval includes zero
    assert apply_verdict_rule(0.60, 0.55, -0.01, 0.09, 0.54) == nothing
    # beats the baseline, but not the majority guess
    assert apply_verdict_rule(0.53, 0.48, 0.01, 0.09, 0.54) == nothing
    # significantly WORSE than the baseline is not "helps"
    assert apply_verdict_rule(0.50, 0.58, -0.12, -0.03, 0.48) == nothing
    # a tie with the majority guess is not a win
    assert apply_verdict_rule(0.54, 0.50, 0.01, 0.07, 0.54) == nothing
