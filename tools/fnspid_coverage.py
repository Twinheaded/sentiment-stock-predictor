"""Measure what the FNSPID slice can support (PHI-171, Phase B).

Reads the gitignored slice written by tools/fnspid_slice.py and writes two
committed files that hold numbers only, no article text:

    docs/analysis/fnspid-coverage-data.json    every figure, machine-readable
    docs/analysis/fnspid-coverage-tables.md    the same figures as tables

The written report, docs/analysis/fnspid-coverage.md, quotes these tables.

Usage, from the repo root:

    ./.venv/Scripts/python tools/fnspid_coverage.py

Definitions used throughout
---------------------------
* An article's day is the calendar date in its ``Date`` cell, as written (UTC).
  No time-zone shift is applied here; choosing one is P2's job.
* The trading calendar is the union of the dates in the listed tickers' price
  files. No market-calendar package is installed, and this needs none.
* "Article text" means the ``Article`` cell is not blank. "Summary" means at
  least one of the four summary cells is not blank. "Title only" means neither.
* Up day: the next trading day's adjusted close is higher than today's. The
  last day of a series has no next day, so it is left out (see NEW-01).
* Projected test days = int((usable days - warm-up rows) * test share), the
  same arithmetic as src/features/engineering.py. The warm-up is the number of
  rows today's feature step loses to indicator windows and lags (151 -> 118).
* The plus-or-minus is the 95% binomial half-width at 50% accuracy:
  1.96 * sqrt(0.25 / n).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fnspid_slice import load_config  # noqa: E402

csv.field_size_limit(2**31 - 1)

DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):(\d{2}) (\S+)$")
SUMMARY_COLUMNS = ["Lsa_summary", "Luhn_summary", "Textrank_summary", "Lexrank_summary"]


def _shape(text: str) -> str:
    """'2023-12-16 23:00:00 UTC' -> '9999-99-99 99:99:99 AAA' (a format fingerprint)."""
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", text))


def half_width(n: int) -> float | None:
    return round(1.96 * math.sqrt(0.25 / n), 4) if n > 0 else None


# --- loading ----------------------------------------------------------------

def load_news(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read one ticker's slice. Keep the date, the time and three flags per row."""
    rows = []
    shapes, zones = Counter(), Counter()
    unparsed = 0
    with open(path, newline="", encoding="utf-8", errors="surrogateescape") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            date_text = row["Date"].strip()
            shapes[_shape(date_text)] += 1
            match = DATE_RE.match(date_text)
            if not match:
                unparsed += 1
                continue
            zones[match.group(5)] += 1
            has_article = bool(row["Article"].strip())
            has_summary = any(row[c].strip() for c in SUMMARY_COLUMNS)
            rows.append((match.group(1), int(match.group(2)),
                         f"{match.group(2)}:{match.group(3)}:{match.group(4)}",
                         has_article, has_summary))
    frame = pd.DataFrame(rows, columns=["day", "hour", "time", "has_article", "has_summary"])
    frame["day"] = pd.to_datetime(frame["day"], errors="coerce")
    bad_dates = int(frame["day"].isna().sum())
    frame = frame.dropna(subset=["day"])
    meta = {"rows": len(rows) + unparsed, "unparsed_dates": unparsed + bad_dates,
            "date_shapes": dict(shapes.most_common(5)), "time_zones": dict(zones)}
    return frame, meta


def load_prices(path: Path) -> pd.DataFrame:
    """Read one ticker's prices by column NAME (the column order varies by file)."""
    frame = pd.read_csv(path)
    frame.columns = [c.strip().lower() for c in frame.columns]
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


# --- measurements -----------------------------------------------------------

def per_year(news: pd.DataFrame, calendar: pd.DatetimeIndex, price_days: pd.DatetimeIndex) -> list[dict]:
    out = []
    if news.empty:
        return out
    trading = set(calendar)
    for year, group in news.groupby(news["day"].dt.year):
        days = set(group["day"])
        n = len(group)
        title_only = int((~group["has_article"] & ~group["has_summary"]).sum())
        out.append({
            "year": int(year),
            "articles": n,
            "days_with_news": len(days),
            "trading_days_with_news": len(days & trading),
            "trading_days_in_price_file": int((price_days.year == year).sum()),
            "share_article_text": round(float(group["has_article"].mean()), 4),
            "share_summary": round(float(group["has_summary"].mean()), 4),
            "share_title_only": round(title_only / n, 4),
        })
    return out


def non_trading(news: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    if news.empty:
        return {"articles": 0, "non_trading_day": 0, "weekend": 0, "weekday_holiday": 0,
                "after_calendar_end": 0, "share_non_trading": None}
    end = calendar.max()
    inside = news[news["day"] <= end]
    off = inside[~inside["day"].isin(calendar)]
    weekend = int((off["day"].dt.dayofweek >= 5).sum())
    return {
        "articles": len(news),
        "non_trading_day": len(off),
        "weekend": weekend,
        "weekday_holiday": len(off) - weekend,
        "after_calendar_end": int((news["day"] > end).sum()),
        "share_non_trading": round(len(off) / len(inside), 4) if len(inside) else None,
    }


def time_of_day(news: pd.DataFrame) -> dict:
    if news.empty:
        return {"articles": 0}
    hours = news["hour"].value_counts().sort_index()
    return {
        "articles": len(news),
        "share_midnight": round(float((news["time"] == "00:00:00").mean()), 4),
        "share_on_the_hour": round(float(news["time"].str.endswith(":00:00").mean()), 4),
        "distinct_times": int(news["time"].nunique()),
        "by_hour_utc": {int(h): int(c) for h, c in hours.items()},
    }


def price_summary(prices: pd.DataFrame, calendar: pd.DatetimeIndex,
                  seam_check_from: pd.Timestamp) -> dict:
    first, last = prices["date"].min(), prices["date"].max()
    window = calendar[(calendar >= first) & (calendar <= last)]
    # Seams: a real one-day move this large is rare, and a dividend can't make
    # the adjusted and unadjusted returns differ by 2 points. Either one marks a
    # day where the file was stitched together from two downloads.
    # Checked from the analysis period on; decades-old rows aren't used.
    recent = prices[prices["date"] >= seam_check_from]
    close_ret = recent["close"].pct_change()
    gap = (recent["adj close"].pct_change() - close_ret).abs()
    jump_days = recent.loc[close_ret.abs() > 0.5, "date"]
    gap_days = recent.loc[gap > 0.02, "date"]
    return {
        "close_jumps_over_50pct": [d.strftime("%Y-%m-%d") for d in jump_days],
        "largest_close_move": round(float(close_ret.abs().max()), 4),
        "adj_close_seams": [d.strftime("%Y-%m-%d") for d in gap_days],
        "largest_adj_vs_close_gap": round(float(gap.max()), 4),
        "adj_equals_close_on_last_day": bool(
            abs(prices["adj close"].iloc[-1] - prices["close"].iloc[-1]) < 1e-9),
        "rows": len(prices),
        "first_date": first.strftime("%Y-%m-%d"),
        "last_date": last.strftime("%Y-%m-%d"),
        "duplicate_dates": int(prices["date"].duplicated().sum()),
        "calendar_days_missing": int(len(window.difference(prices["date"]))),
        "columns": list(prices.columns),
    }


def compare_with_old_cache(new: pd.DataFrame, old_path: Path) -> dict:
    old = pd.read_csv(old_path)
    old["date"] = pd.to_datetime(old["Date"])
    merged = old.merge(new, on="date", how="inner")
    out = {"old_file": old_path.relative_to(ROOT).as_posix(), "old_columns": list(old.columns[:-1]),
           "old_rows": len(old), "new_rows_in_old_range": int(new["date"].between(
               old["date"].min(), old["date"].max()).sum()), "matched_rows": len(merged)}
    for column in ("close", "adj close"):
        rel = (merged[column] - merged["Close"]).abs() / merged["Close"]
        worst = rel.idxmax()
        out[f"fnspid_{column.replace(' ', '_')}_vs_old_close"] = {
            "max_relative_difference": round(float(rel.max()), 6),
            "median_relative_difference": round(float(rel.median()), 6),
            "date_of_max": merged.loc[worst, "date"].strftime("%Y-%m-%d"),
            "fnspid_value": round(float(merged.loc[worst, column]), 4),
            "old_value": round(float(merged.loc[worst, "Close"]), 4),
            "max_by_year": {str(y): round(float(v), 4)
                            for y, v in rel.groupby(merged["date"].dt.year).max().items()},
        }
    out["dates_only_in_old_cache"] = [
        d.strftime("%Y-%m-%d") for d in sorted(set(old["date"]) - set(new["date"]))]
    return out


def projection(name: str, news_days: set, prices: pd.DataFrame, start: pd.Timestamp,
               test_share: float, warmup: int) -> dict:
    prices = prices[prices["date"] >= start].reset_index(drop=True)
    if prices.empty:
        return {"name": name, "price_days": 0}
    up = (prices["adj close"].shift(-1) > prices["adj close"]).iloc[:-1]
    has_news = prices["date"].isin(news_days)
    news_rows = prices[has_news]

    def test_n(days: int) -> int:
        return max(0, int((days - warmup) * test_share))

    n_news, n_all = test_n(len(news_rows)), test_n(len(prices))
    out = {
        "name": name,
        "period_start": prices["date"].min().strftime("%Y-%m-%d"),
        "period_end": prices["date"].max().strftime("%Y-%m-%d"),
        "price_days": len(prices),
        "news_days": len(news_rows),
        "share_of_price_days_with_news": round(len(news_rows) / len(prices), 4),
        "test_days_news_only": n_news,
        "plus_minus_news_only": half_width(n_news),
        "test_days_all_trading_days": n_all,
        "plus_minus_all_trading_days": half_width(n_all),
        "share_up_days": round(float(up.mean()), 4),
        "majority_guess_accuracy": round(float(max(up.mean(), 1 - up.mean())), 4),
    }
    if n_news:
        test_window = news_rows.iloc[-n_news:]
        out["test_window_start_news_only"] = test_window["date"].min().strftime("%Y-%m-%d")
        window_up = up.reindex(test_window.index).dropna()
        if len(window_up):
            share = float(window_up.astype(bool).mean())
            out["share_up_days_in_test_window"] = round(share, 4)
            out["majority_guess_accuracy_in_test_window"] = round(max(share, 1 - share), 4)
    return out


def top_symbols(counts_path: Path, start_year: int, n: int) -> dict:
    counts = pd.read_csv(counts_path, dtype={"symbol": str, "year": str}, keep_default_na=False)
    total_all = counts.groupby("symbol")["articles"].sum()
    in_range = counts[counts["year"].str.isdigit()]
    in_range = in_range[in_range["year"].astype(int) >= start_year]
    by_symbol = in_range.groupby("symbol").agg(
        articles=("articles", "sum"), years=("year", "nunique"))
    top = by_symbol.sort_values("articles", ascending=False).head(n)
    by_year = counts.groupby("year")["articles"].sum()
    return {
        "symbols": int(total_all.size),
        "articles": int(total_all.sum()),
        "articles_by_year": {str(y): int(c) for y, c in by_year.items()},
        "top": [{"symbol": s, "articles": int(r.articles), "years_with_news": int(r.years)}
                for s, r in top.iterrows()],
        "median_articles_per_symbol": float(total_all.median()),
    }


# --- output -----------------------------------------------------------------

def _table(headers: list[str], rows: list[list]) -> str:
    def cell(value) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.4f}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def render(data: dict) -> str:
    cfg = data["settings"]
    parts = [
        "# FNSPID coverage tables",
        "",
        "Generated by `tools/fnspid_coverage.py` from the local slice. Don't edit by hand.",
        "Counts only; no article text. The definitions are in that script's docstring.",
        "",
        "## 1. Articles per ticker",
        "",
        _table(
            ["Ticker", "Articles", "First day", "Last day", "Article text", "Summary",
             "Title only", "Unparsed dates"],
            [[t, d["articles"], d["first_day"], d["last_day"], _pct(d["share_article_text"]),
              _pct(d["share_summary"]), _pct(d["share_title_only"]), d["unparsed_dates"]]
             for t, d in data["tickers"].items()],
        ),
        "",
        "## 2. Per ticker and year",
        "",
        "\"Trading days with news\" counts days in the trading calendar with at least one article.",
        "\"Price days\" is the number of rows in that ticker's price file for the year.",
    ]
    for ticker, d in data["tickers"].items():
        parts += ["", f"### {ticker}", ""]
        if not d["per_year"]:
            parts.append("No rows in the news file.")
            continue
        parts.append(_table(
            ["Year", "Articles", "Days with news", "Trading days with news", "Price days",
             "Article text", "Summary", "Title only"],
            [[str(y["year"]), y["articles"], y["days_with_news"], y["trading_days_with_news"],
              y["trading_days_in_price_file"], _pct(y["share_article_text"]),
              _pct(y["share_summary"]), _pct(y["share_title_only"])] for y in d["per_year"]],
        ))
    parts += [
        "", "## 3. Articles dated on non-trading days", "",
        _table(
            ["Ticker", "Articles", "On non-trading days", "Weekend", "Weekday holiday",
             "Share", "After the price data ends"],
            [[t, d["non_trading"]["articles"], d["non_trading"]["non_trading_day"],
              d["non_trading"]["weekend"], d["non_trading"]["weekday_holiday"],
              _pct(d["non_trading"]["share_non_trading"]), d["non_trading"]["after_calendar_end"]]
             for t, d in data["tickers"].items()],
        ),
        "", "## 4. The Date column", "",
        f"Formats seen across the slice (digits shown as 9, letters as A): "
        f"`{json.dumps(data['date_column']['shapes'])}`",
        "",
        f"Time-zone labels seen: `{json.dumps(data['date_column']['time_zones'])}`",
        "",
        _table(
            ["Ticker", "Articles", "Exactly 00:00:00", "On the hour", "Distinct times"],
            [[t, d["time_of_day"].get("articles", 0), _pct(d["time_of_day"].get("share_midnight")),
              _pct(d["time_of_day"].get("share_on_the_hour")),
              d["time_of_day"].get("distinct_times")] for t, d in data["tickers"].items()],
        ),
        "", "Articles by hour of day (UTC), all listed tickers together:", "",
        _table(["Hour (UTC)", "Articles", "Share"],
               [[f"{h:02d}", c, _pct(c / max(1, data["date_column"]["articles"]))]
                for h, c in sorted((int(k), v) for k, v in data["date_column"]["by_hour_utc"].items())]),
        "", "## 5. Prices", "",
        _table(
            ["Ticker", "Archive member", "Rows", "First date", "Last date", "Duplicate dates",
             "Calendar days missing"],
            [[t, p.get("member", "none"), p.get("rows"), p.get("first_date"), p.get("last_date"),
              p.get("duplicate_dates"), p.get("calendar_days_missing")]
             for t, p in data["prices"].items()],
        ),
        "", "### Seams in the price files", "",
        f"Checked from {cfg['period_start']} on. A close-to-close move over 50%, or a day where "
        "the adjusted and unadjusted returns differ by more than 2 points, marks a join between "
        "two downloads.",
        "",
        _table(
            ["Ticker", "Close moves over 50%", "Largest close move", "Adj close seams",
             "Largest adj-vs-close gap"],
            [[t, ", ".join(p["close_jumps_over_50pct"]) or "none", _pct(p["largest_close_move"]),
              ", ".join(p["adj_close_seams"]) or "none", _pct(p["largest_adj_vs_close_gap"])]
             for t, p in data["prices"].items() if p.get("rows")],
        ),
        "", "### IBM against the old cache", "",
        f"`{json.dumps(data['ibm_vs_old_cache'], indent=2)}`".replace("`{", "```json\n{").replace("}`", "}\n```"),
        "", "## 6. Projected test-set size", "",
        f"Period: from {cfg['period_start']} or the first price date, whichever is later, to the "
        f"last price date. Test share {cfg['test_share']}, warm-up {cfg['warmup_rows']} rows.",
        "\"News days\" are trading days with at least one article. \"All days\" assumes a later "
        "milestone keeps no-news days too.",
        "",
        _table(
            ["Series", "From", "To", "Price days", "News days", "With news", "Test days (news days)",
             "± (news days)", "Test days (all days)", "± (all days)", "Test window starts"],
            [[p["name"], p.get("period_start"), p.get("period_end"), p.get("price_days"),
              p.get("news_days"), _pct(p.get("share_of_price_days_with_news")),
              p.get("test_days_news_only"), _pct(p.get("plus_minus_news_only")),
              p.get("test_days_all_trading_days"), _pct(p.get("plus_minus_all_trading_days")),
              p.get("test_window_start_news_only")] for p in data["projections"]],
        ),
        "", "## 7. Up days and the majority-guess baseline", "",
        _table(
            ["Series", "Up days", "Majority-guess accuracy", "Up days in test window",
             "Majority-guess accuracy in test window"],
            [[p["name"], _pct(p.get("share_up_days")), _pct(p.get("majority_guess_accuracy")),
              _pct(p.get("share_up_days_in_test_window")),
              _pct(p.get("majority_guess_accuracy_in_test_window"))]
             for p in data["projections"] if p.get("price_days")],
        ),
        "", "## 8. The whole file", "",
        f"{data['whole_file']['symbols']:,} symbols, {data['whole_file']['articles']:,} counted "
        f"articles. Median articles per symbol: {data['whole_file']['median_articles_per_symbol']:.0f}.",
        "",
        f"Top {len(data['whole_file']['top'])} symbols by articles from {cfg['period_start'][:4]} on:",
        "",
        _table(["Symbol", "Articles", "Years with news"],
               [[r["symbol"], r["articles"], r["years_with_news"]] for r in data["whole_file"]["top"]]),
        "", "Articles by year, all symbols:", "",
        _table(["Year", "Articles"],
               [[y, c] for y, c in data["whole_file"]["articles_by_year"].items()]),
        "",
    ]
    return "\n".join(parts)


def main() -> int:
    cfg = load_config()
    cov = cfg["coverage"]
    tickers = cfg["tickers"]
    news_dir, prices_dir = ROOT / cfg["paths"]["news_dir"], ROOT / cfg["paths"]["prices_dir"]
    stats = json.loads((ROOT / cfg["paths"]["stats"]).read_text(encoding="utf-8"))
    members = stats.get("prices", {}).get("members", {})
    start = pd.Timestamp(cov["period_start"])

    prices = {t: load_prices(prices_dir / f"{t}.csv") for t in tickers
              if (prices_dir / f"{t}.csv").exists()}
    calendar = pd.DatetimeIndex(sorted(set().union(*(set(p["date"]) for p in prices.values()))))

    news, data_tickers = {}, {}
    shapes, zones, hours = Counter(), Counter(), Counter()
    for ticker in tickers:
        frame, meta = load_news(news_dir / f"{ticker}.csv")
        news[ticker] = frame
        shapes.update(meta["date_shapes"])
        zones.update(meta["time_zones"])
        tod = time_of_day(frame)
        hours.update(tod.get("by_hour_utc", {}))
        price_days = pd.DatetimeIndex(prices[ticker]["date"]) if ticker in prices else pd.DatetimeIndex([])
        title_only = (~frame["has_article"] & ~frame["has_summary"]) if len(frame) else None
        data_tickers[ticker] = {
            "articles": meta["rows"],
            "unparsed_dates": meta["unparsed_dates"],
            "first_day": frame["day"].min().strftime("%Y-%m-%d") if len(frame) else None,
            "last_day": frame["day"].max().strftime("%Y-%m-%d") if len(frame) else None,
            "share_article_text": round(float(frame["has_article"].mean()), 4) if len(frame) else None,
            "share_summary": round(float(frame["has_summary"].mean()), 4) if len(frame) else None,
            "share_title_only": round(float(title_only.mean()), 4) if len(frame) else None,
            "per_year": per_year(frame, calendar, price_days),
            "non_trading": non_trading(frame, calendar),
            "time_of_day": tod,
        }

    data_prices = {}
    for ticker in tickers:
        if ticker in prices:
            data_prices[ticker] = {"member": members.get(ticker), **price_summary(prices[ticker], calendar, start)}
        else:
            data_prices[ticker] = {"member": None}

    # One series per symbol, then one per company where a company has two symbols.
    series = [(t, [t], t) for t in tickers]
    series += [(c["name"], c["news_symbols"], c["price_symbol"]) for c in cov["companies"]]
    projections = []
    for name, news_symbols, price_symbol in series:
        if price_symbol not in prices:
            projections.append({"name": name, "price_days": 0, "note": "no price file"})
            continue
        days = set().union(*(set(news[s]["day"]) for s in news_symbols))
        projections.append(projection(name, days, prices[price_symbol], start,
                                      cov["test_share"], cov["warmup_rows"]))

    by_name = {p["name"]: p for p in projections}
    for pool in cov["pools"]:
        members_ = [by_name[m] for m in pool["members"] if by_name.get(m, {}).get("price_days")]
        n_news = sum(p["test_days_news_only"] for p in members_)
        n_all = sum(p["test_days_all_trading_days"] for p in members_)
        projections.append({
            "name": pool["name"], "price_days": sum(p["price_days"] for p in members_),
            "news_days": sum(p["news_days"] for p in members_),
            "share_of_price_days_with_news": round(
                sum(p["news_days"] for p in members_) / sum(p["price_days"] for p in members_), 4),
            "test_days_news_only": n_news, "plus_minus_news_only": half_width(n_news),
            "test_days_all_trading_days": n_all, "plus_minus_all_trading_days": half_width(n_all),
            "members": [p["name"] for p in members_],
        })

    data = {
        "settings": {"period_start": cov["period_start"], "test_share": cov["test_share"],
                     "warmup_rows": cov["warmup_rows"],
                     "calendar_first": calendar.min().strftime("%Y-%m-%d"),
                     "calendar_last": calendar.max().strftime("%Y-%m-%d"),
                     "calendar_days": len(calendar)},
        "tickers": data_tickers,
        "date_column": {"shapes": dict(shapes), "time_zones": dict(zones),
                        "by_hour_utc": {str(k): v for k, v in sorted(hours.items())},
                        "articles": sum(hours.values())},
        "prices": data_prices,
        "ibm_vs_old_cache": compare_with_old_cache(prices["IBM"], ROOT / cov["old_ibm_cache"]),
        "projections": projections,
        "whole_file": top_symbols(ROOT / cfg["paths"]["counts"], int(cov["period_start"][:4]),
                                  cov["top_symbols"]),
    }
    out_json = ROOT / cov["data_out"]
    out_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (ROOT / cov["tables_out"]).write_text(render(data), encoding="utf-8", newline="\n")
    print(f"wrote {cov['data_out']} and {cov['tables_out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
