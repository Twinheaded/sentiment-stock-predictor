"""From scored FNSPID articles to one row per trading day (P2, PHI-172).

No model code here: these are the rules that decide WHICH articles count and
WHICH trading day each one feeds. They are plain functions so they can be
tested on made-up data.

The rules (set on PHI-172):

  * The day rule. FNSPID's ``Date`` holds a date with no usable time of day,
    so an article can't be shown to have come out before its own day's close.
    An article therefore feeds the first trading day strictly AFTER its date:
    the articles for trading day T are those dated on or after the previous
    trading day and before T. Friday, Saturday and Sunday articles feed
    Monday; an article dated on a holiday feeds the next open day.
  * Repeats. The same title on the same date counts once (titles compared
    after trimming spaces).
  * Company-naming titles. A second pair of columns counts only titles that
    name the company, by a keyword list kept in the config.
"""
import re

import numpy as np
import pandas as pd

DATE_COLUMN = "Date"
TITLE_COLUMN = "Article_title"

# The committed daily file: every trading day in the period, counts and mean
# scores only. No text.
DAILY_COLUMNS = [
    "date",
    "article_count",
    "sentiment_score",
    "company_article_count",
    "company_sentiment_score",
]


def parse_article_dates(raw):
    """Return the calendar date of each FNSPID ``Date`` value (NaT if unreadable).

    Values look like ``2023-12-16 00:00:00 UTC``. Only the date part is used:
    99.7% of the slice is stamped midnight, so the time carries no information.
    """
    text = pd.Series(raw).astype(str).str.slice(0, 10)
    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def next_trading_day(article_dates, trading_days):
    """Map each article date to the first trading day strictly after it.

    Returns NaT for an article dated on or after the last trading day (there
    is no later day for it to feed) and for an unreadable date.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(trading_days)).sort_values().unique()
    dates = pd.Series(pd.to_datetime(article_dates))
    values = dates.to_numpy(dtype="datetime64[ns]")
    # side="right": the first calendar entry greater than the article's date.
    positions = np.searchsorted(
        calendar.to_numpy(dtype="datetime64[ns]"), values, side="right")
    out = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    usable = (positions < len(calendar)) & ~np.isnat(values)
    out[usable] = calendar.to_numpy(dtype="datetime64[ns]")[positions[usable]]
    return pd.Series(out, index=dates.index)


def flag_repeats(article_dates, titles):
    """True for every row that repeats an earlier row's (date, trimmed title)."""
    key = pd.DataFrame({
        "date": pd.Series(article_dates).to_numpy(),
        "title": pd.Series(titles).astype(str).str.strip().to_numpy(),
    })
    return pd.Series(key.duplicated(keep="first").to_numpy(),
                     index=pd.Series(titles).index)


def names_company(titles, phrases, symbols):
    """True where a title names the company.

    ``phrases`` match as whole words in any letter case ("coke" matches
    "Coke" but not "Coker"). ``symbols`` match as whole words in the given
    case only ("KO" doesn't match "Kohl's" or "ko").
    """
    titles = pd.Series(titles).astype(str)
    found = pd.Series(False, index=titles.index)
    if phrases:
        pattern = r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b"
        found |= titles.str.contains(pattern, case=False, regex=True)
    if symbols:
        pattern = r"\b(?:" + "|".join(re.escape(s) for s in symbols) + r")\b"
        found |= titles.str.contains(pattern, case=True, regex=True)
    return found


def prepare_articles(news, trading_days, phrases, symbols):
    """Apply the article rules to an FNSPID news frame. Scores nothing.

    Returns one row per source row, in source order, with:
    ``row`` (position in the source file), ``article_date``, ``title``
    (trimmed), ``is_repeat``, ``names_company`` and ``trading_day``.
    """
    articles = pd.DataFrame({
        "row": np.arange(len(news)),
        "article_date": parse_article_dates(news[DATE_COLUMN]).to_numpy(),
        "title": news[TITLE_COLUMN].astype(str).str.strip().to_numpy(),
    })
    articles["is_repeat"] = flag_repeats(
        articles["article_date"], articles["title"]).to_numpy()
    articles["names_company"] = names_company(
        articles["title"], phrases, symbols).to_numpy()
    articles["trading_day"] = next_trading_day(
        articles["article_date"], trading_days).to_numpy()
    return articles


def build_daily_scores(articles, trading_days, start_date, end_date):
    """Aggregate scored articles to one row per trading day in the period.

    ``articles`` is ``prepare_articles`` output plus a ``finbert_score``
    column. A day with no articles gets a count of 0 and an empty score.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(trading_days)).sort_values().unique()
    period = calendar[(calendar >= pd.Timestamp(start_date))
                      & (calendar <= pd.Timestamp(end_date))]

    counted = articles[~articles["is_repeat"] & articles["trading_day"].notna()]

    def per_day(frame):
        grouped = frame.groupby("trading_day")["finbert_score"]
        return (grouped.size().reindex(period, fill_value=0),
                grouped.mean().reindex(period))

    all_count, all_mean = per_day(counted)
    company_count, company_mean = per_day(counted[counted["names_company"]])

    daily = pd.DataFrame({
        "date": period.strftime("%Y-%m-%d"),
        "article_count": all_count.to_numpy().astype("int64"),
        "sentiment_score": all_mean.to_numpy().astype("float64"),
        "company_article_count": company_count.to_numpy().astype("int64"),
        "company_sentiment_score": company_mean.to_numpy().astype("float64"),
    })
    return daily[DAILY_COLUMNS]


def summarise_articles(articles, daily, start_date, end_date):
    """Counts that show where every source row went. Numbers only."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    unreadable = articles["article_date"].isna()
    no_day = articles["trading_day"].isna() & ~unreadable
    in_period = articles["trading_day"].between(start, end)
    outside = articles["trading_day"].notna() & ~in_period
    repeats = articles["is_repeat"]
    counted = in_period & ~repeats
    return {
        "source_rows": int(len(articles)),
        "unreadable_date": int(unreadable.sum()),
        "dated_on_or_after_last_trading_day": int(no_day.sum()),
        "feeds_a_day_outside_the_period": int(outside.sum()),
        "feeds_a_day_in_the_period": int(in_period.sum()),
        "same_date_repeats_all_rows": int(repeats.sum()),
        "same_date_repeats_in_the_period": int((in_period & repeats).sum()),
        "counted_in_daily_file": int(counted.sum()),
        "counted_naming_the_company": int(
            (counted & articles["names_company"]).sum()),
        "titles_naming_the_company_all_rows": int(articles["names_company"].sum()),
        "trading_days_in_period": int(len(daily)),
        "days_with_news": int((daily["article_count"] > 0).sum()),
        "days_with_company_news": int((daily["company_article_count"] > 0).sum()),
        "daily_count_total": int(daily["article_count"].sum()),
        "daily_company_count_total": int(daily["company_article_count"].sum()),
    }
