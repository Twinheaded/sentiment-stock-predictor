"""Feature engineering for the classification pipeline (reworked in P2, PHI-172).

Inputs: FNSPID daily prices for one ticker and that ticker's daily FinBERT
score file (one row per trading day). Output: one row per modelled trading
day T, with a target for T and features that were all knowable before T's
open.

The timing rules:

  * Row T predicts day T. Two targets exist for every row:
      strict: T closes above T's own open
      loose:  T closes above the previous trading day's close
    A row whose target can't be computed (the first day has no previous
    close) has no label and is dropped. No label is ever filled in.
  * Price-based features for T use prices up to the PREVIOUS close only.
    They are computed on the day they describe and then moved down one row,
    which is why every one of them is named ``prev_...``.
  * The sentiment score for T comes from articles dated before T (the day
    rule in ``src/sentiment/daily.py``).
  * Lags count trading days. A lag that lands on a day with no news uses a
    score of 0 and a count of 0.
  * Only days that have news are modelled.
  * ``exclude_features`` removes named features from both models. It is empty
    by default; P3's exploratory run uses it to drop the dollar-level features.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
from src.data.splitting import chronological_split

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TARGETS = ("strict", "loose")

# Which daily-file columns each article filter reads: (count, score).
ARTICLE_FILTERS = {
    "all": ("article_count", "sentiment_score"),
    "company": ("company_article_count", "company_sentiment_score"),
}

# Indicators computed on the day they describe, before the one-row shift.
_INDICATORS = ["Return", "SMA_10", "EMA_20", "Volatility_10", "Momentum_5",
               "Price_SMA_Ratio", "RSI_14"]
_LAGGED_INDICATORS = ["Return", "Volatility_10"]


def load_fnspid_prices(price_file) -> pd.DataFrame:
    """Read one FNSPID price file: ``Date, Open, High, Low, Close, Volume``.

    FNSPID's files list the newest row first, use lower-case names, and vary
    in column order, so columns are read by name and rows are sorted oldest
    first. ``adj close`` is not used: it has a seam in 2020 (see
    ``data/README.md``).
    """
    raw = pd.read_csv(price_file)
    raw.columns = [str(name).strip().lower() for name in raw.columns]
    missing = [c for c in ["date", "open", "high", "low", "close", "volume"]
               if c not in raw.columns]
    if missing:
        raise ValueError(f"{price_file}: missing price column(s) {missing}")

    prices = pd.DataFrame({
        "Date": pd.to_datetime(raw["date"]),
        "Open": raw["open"].astype("float64"),
        "High": raw["high"].astype("float64"),
        "Low": raw["low"].astype("float64"),
        "Close": raw["close"].astype("float64"),
        "Volume": raw["volume"].astype("float64"),
    })
    prices = prices.sort_values("Date").reset_index(drop=True)
    if prices["Date"].duplicated().any():
        raise ValueError(f"{price_file}: a date appears more than once")
    return prices


def load_daily_scores(sentiment_file, article_filter: str = "all") -> pd.DataFrame:
    """Read a daily score file as ``Date, news_count, sentiment_score``."""
    if article_filter not in ARTICLE_FILTERS:
        raise ValueError(
            f"unknown article_filter {article_filter!r}; "
            f"expected one of {sorted(ARTICLE_FILTERS)}")
    count_column, score_column = ARTICLE_FILTERS[article_filter]
    daily = pd.read_csv(sentiment_file)
    return pd.DataFrame({
        "Date": pd.to_datetime(daily["date"]),
        "news_count": daily[count_column].astype("int64"),
        "sentiment_score": daily[score_column].astype("float64"),
    })


def load_and_merge_data(
    price_file,
    sentiment_file,
    start_date: str,
    end_date: str,
    article_filter: str = "all",
) -> pd.DataFrame:
    """Prices and daily scores for every trading day in the period.

    Every trading day is kept, with or without news (the lag features need
    the no-news days). The daily file must cover every trading day; if it
    doesn't, it was built for a different period or ticker.
    """
    prices = load_fnspid_prices(price_file)
    in_period = (prices["Date"] >= pd.Timestamp(start_date)) & (
        prices["Date"] <= pd.Timestamp(end_date))
    prices = prices[in_period].reset_index(drop=True)
    print(f"  ✓ Loaded prices: {len(prices)} trading days "
          f"({start_date} to {end_date})")

    daily = load_daily_scores(sentiment_file, article_filter)
    print(f"  ✓ Loaded daily scores: {len(daily)} rows "
          f"(article filter: {article_filter})")

    merged = prices.merge(daily, on="Date", how="left")
    uncovered = merged["news_count"].isna()
    if uncovered.any():
        first = merged.loc[uncovered, "Date"].iloc[0].date()
        raise ValueError(
            f"{sentiment_file} has no row for {int(uncovered.sum())} trading "
            f"day(s) in the period (first: {first}). Re-run "
            "`python main.py analyze-sentiment` for this ticker and period.")
    merged["news_count"] = merged["news_count"].astype("int64")
    # A day with no articles has no score, whatever the file holds.
    merged.loc[merged["news_count"] == 0, "sentiment_score"] = np.nan

    print(f"  ✓ Merged: {len(merged)} trading days, "
          f"{int((merged['news_count'] > 0).sum())} with news")
    return merged


class StockFeatureEngineer:
    """Builds targets, features and the chronological split."""

    def __init__(self, target: str = "strict", lags: Sequence[int] = (1, 2, 3),
                 exclude_features: Sequence[str] = ()):
        if target not in TARGETS:
            raise ValueError(
                f"unknown target {target!r}; expected one of {TARGETS}")
        self.target = target
        self.lags = [int(lag) for lag in lags]
        self.exclude_features = list(exclude_features or [])
        self.scaler = None
        self.feature_columns = None

    # -- feature names --------------------------------------------------------

    def price_feature_names(self) -> List[str]:
        names = [f"prev_{c}" for c in PRICE_COLUMNS + _INDICATORS]
        for column in _LAGGED_INDICATORS:
            names += [f"prev_{column}_lag_{lag}" for lag in self.lags]
        return names

    def sentiment_feature_names(self) -> List[str]:
        names = ["sentiment_score", "news_count"]
        names += [f"sentiment_score_lag_{lag}" for lag in self.lags]
        names += [f"news_count_lag_{lag}" for lag in self.lags]
        names += ["sentiment_volatility", "sentiment_volume"]
        return names

    # -- steps ----------------------------------------------------------------

    def add_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ``target_strict`` and ``target_loose`` (1.0 up, 0.0 not, NaN unknown)."""
        out = df.copy()
        out["target_strict"] = (out["Close"] > out["Open"]).astype("float64")

        previous_close = out["Close"].shift(1)
        loose = (out["Close"] > previous_close).astype("float64")
        # No previous close means no label. `x > NaN` is False, which would
        # read as "down"; that is the made-up label NEW-01 found.
        loose[previous_close.isna()] = np.nan
        out["target_loose"] = loose
        return out

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add the ``prev_*`` features: indicators as of the previous close."""
        import pandas_ta as ta

        close = df["Close"]
        same_day = df[PRICE_COLUMNS].copy()
        same_day["Return"] = close.pct_change()
        same_day["SMA_10"] = close.rolling(window=10).mean()
        same_day["EMA_20"] = close.ewm(span=20, adjust=False).mean()
        same_day["Volatility_10"] = same_day["Return"].rolling(window=10).std()
        same_day["Momentum_5"] = close - close.shift(5)
        same_day["Price_SMA_Ratio"] = close / same_day["SMA_10"]
        same_day["RSI_14"] = ta.rsi(close, length=14)
        for column in _LAGGED_INDICATORS:
            for lag in self.lags:
                same_day[f"{column}_lag_{lag}"] = same_day[column].shift(lag)

        # Everything above describes its own day. Moving it down one row gives
        # day T the values as of the previous trading day's close.
        previous = same_day.shift(1).add_prefix("prev_")
        return pd.concat([df, previous[self.price_feature_names()]], axis=1)

    def add_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add sentiment lags and the two interactions."""
        out = df.copy()
        # For lags only: a day with no news counts as score 0, count 0.
        score_or_zero = out["sentiment_score"].fillna(0.0)
        for lag in self.lags:
            out[f"sentiment_score_lag_{lag}"] = score_or_zero.shift(lag)
        for lag in self.lags:
            out[f"news_count_lag_{lag}"] = out["news_count"].shift(lag)

        out["sentiment_volatility"] = (
            out["sentiment_score"] * out["prev_Volatility_10"])
        # log(1 + volume) keeps the product on a workable scale.
        out["sentiment_volume"] = (
            out["sentiment_score"] * np.log1p(out["prev_Volume"]))
        return out

    def build_feature_table(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
        """Return ``(table, feature_names, row_counts)``.

        ``table`` has ``Date``, every feature and ``target``, one row per
        modelled day. ``row_counts`` records how many rows survive each step.
        """
        work = df.sort_values("Date").reset_index(drop=True)
        work = self.add_targets(work)
        work = self.add_price_features(work)
        work = self.add_sentiment_features(work)
        work["target"] = work[f"target_{self.target}"]

        price_features = self.price_feature_names()
        all_features = price_features + self.sentiment_feature_names()
        unknown = [name for name in self.exclude_features
                   if name not in all_features]
        if unknown:
            raise ValueError(
                f"exclude_features names unknown feature(s): {unknown}")
        # Rows are chosen on the full feature list, so excluding features
        # removes columns only: the same days are modelled either way.
        features = [name for name in all_features
                    if name not in self.exclude_features]

        has_target = work["target"].notna()
        has_prices = has_target & work[price_features].notna().all(axis=1)
        has_news = has_prices & (work["news_count"] > 0)

        row_counts = {
            "trading_days": int(len(work)),
            "with_target": int(has_target.sum()),
            "with_price_features": int(has_prices.sum()),
            "modelling_rows": int(has_news.sum()),
        }

        table = work.loc[has_news, ["Date"] + features + ["target"]]
        table = table.reset_index(drop=True)
        if table[features + ["target"]].isna().any().any():
            raise ValueError("feature table still holds missing values")
        return table, features, row_counts

    def scale_features(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        X_test: pd.DataFrame,
        method: str = "robust",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Scale with a scaler fitted on the training rows only."""
        print(f"Scaling features using {method} scaler...")
        if method == "standard":
            self.scaler = StandardScaler()
        elif method == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"unknown scaling method {method!r}")

        X_train_scaled = self.scaler.fit_transform(X_train)
        empty = np.array([]).reshape(0, X_train.shape[1])
        X_val_scaled = self.scaler.transform(X_val) if len(X_val) else empty
        X_test_scaled = self.scaler.transform(X_test) if len(X_test) else empty
        print("  ✓ Features scaled.")
        return X_train_scaled, X_val_scaled, X_test_scaled

    def prepare_modeling_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        validation_size: float = 0.1,
        scale: bool = True,
        *,
        split_leftover: str,
    ) -> Dict:
        """Targets, features, chronological split and scaling.

        ``split_leftover`` has no default: see ``src/data/splitting.py``.
        This pipeline's config says "train".
        """
        print(f"Building targets and features (target: {self.target})...")
        table, feature_columns, row_counts = self.build_feature_table(df)
        self.feature_columns = feature_columns

        print(f"  Trading days in the period:   {row_counts['trading_days']}")
        print(f"  With a target:                {row_counts['with_target']}")
        print(f"  With all price features:      {row_counts['with_price_features']}")
        print(f"  With news (rows modelled):    {row_counts['modelling_rows']}")
        up_share = float(table["target"].mean()) if len(table) else float("nan")
        print(f"  Up days among modelled rows:  {up_share * 100:.1f}%")
        print(f"✓ Selected {len(feature_columns)} features.")

        print("\nSplitting data chronologically...")
        X = table[feature_columns]
        y = table["target"].astype("int64")
        dates = table["Date"]

        # The shared splitter (P3). One-day targets need no gap.
        train, validation, _ = chronological_split(
            len(X), test_size=test_size, validation_size=validation_size,
            gap=0, leftover=split_leftover)
        n_train = train.stop
        n_train_val = validation.stop

        X_train, y_train = X.iloc[:n_train], y.iloc[:n_train]
        X_val, y_val = X.iloc[n_train:n_train_val], y.iloc[n_train:n_train_val]
        X_test, y_test = X.iloc[n_train_val:], y.iloc[n_train_val:]

        print(f"  Train set: {len(X_train)} samples")
        print(f"  Val set:   {len(X_val)} samples")
        print(f"  Test set:  {len(X_test)} samples")

        if scale and n_train > 0:
            X_train_s, X_val_s, X_test_s = self.scale_features(
                X_train, X_val, X_test)
        else:
            X_train_s, X_val_s, X_test_s = (
                X_train.values, X_val.values, X_test.values)

        return {
            "X_train": X_train_s, "y_train": y_train.values,
            "X_val": X_val_s, "y_val": y_val.values,
            "X_test": X_test_s, "y_test": y_test.values,
            "dates_train": dates.iloc[:n_train].reset_index(drop=True),
            "dates_val": dates.iloc[n_train:n_train_val].reset_index(drop=True),
            "dates_test": dates.iloc[n_train_val:].reset_index(drop=True),
            "feature_names": feature_columns,
            "row_counts": row_counts,
            "scaler": self.scaler,
        }
