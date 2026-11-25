import numpy as np
import pandas as pd
import pandas_ta as ta
from sklearn.preprocessing import MinMaxScaler

from src.data.prices import load_fnspid_prices, repair_price_seam
from src.data.splitting import chronological_split


def load_forecaster_prices(price_file, start_date, end_date, price_repair):
    """The forecaster's price history: one committed file, read and repaired.

    Reads ``price_file`` with the project's one price reader, applies the
    config's ``price_repair`` (see ``src/data/prices.py``), and keeps the
    rows from ``start_date`` to ``end_date``. Nothing comes from the network: a
    missing file is an error.

    Returns a frame indexed by ``Date`` with ``Open, High, Low, Close, Volume``.
    """
    prices = load_fnspid_prices(price_file)
    prices = repair_price_seam(prices, price_file, price_repair)
    in_period = ((prices["Date"] >= pd.Timestamp(start_date))
                 & (prices["Date"] <= pd.Timestamp(end_date)))
    return prices.loc[in_period].set_index("Date")


def load_and_process_data(
    price_file,
    start_date,
    end_date,
    *,
    n_steps,
    feature_columns,
    lookup_step,
    test_size,
    validation_size,
    split_leftover,
    price_repair,
):
    """Load the committed price file and build the forecaster's data.

    See ``build_forecaster_data`` for what comes back. Every setting is
    required: the values live in configs/config.yaml, not here.
    """
    df = load_forecaster_prices(price_file, start_date, end_date, price_repair)
    print(f"Loaded prices: {len(df)} trading days "
          f"({df.index[0].date()} to {df.index[-1].date()}) from {price_file}")

    return build_forecaster_data(
        df,
        n_steps=n_steps,
        feature_columns=feature_columns,
        lookup_step=lookup_step,
        test_size=test_size,
        validation_size=validation_size,
        split_leftover=split_leftover,
    )


def build_forecaster_data(df, *, n_steps, feature_columns, lookup_step,
                          test_size, validation_size, split_leftover):
    """Turn a price history into scaled train / validation / test sequences.

    No leak from the test period (P3, PHI-173, fixing AUD-004):

    * The samples are split in time order by ``chronological_split``.
    * At each boundary the earlier part gives up ``lookup_step - 1`` samples,
      so no sample in an earlier part shares a target day with a later part.
    * Every scaler is fit on the TRAINING ROWS only: the rows up to the last
      training sample's last target day. Later rows are transformed with
      those scalers, so they can land outside 0..1.

    Returns a dict with ``X_train``/``y_train``, ``X_val``/``y_val``,
    ``X_test``/``y_test``, the ``scalers``, the original ``df``, and a
    description of the split (``split``, ``gap``, ``scaler_fit_rows``,
    ``sample_target_dates``, ``test_dates``).
    """
    if 'Close' not in feature_columns:
        raise ValueError(
            "feature_columns must include 'Close': the targets are scaled "
            "closing prices")

    # Prepare result dictionary and handle missing values
    result = {'df': df.copy()} # Store original df before processing
    df = df.copy()

    # Calculate technical indicators using pandas_ta. Each one looks only at
    # the past, so a later price never changes an earlier row.
    df['Return'] = df['Close'].pct_change()
    df.ta.sma(length=10, append=True, col_names=('SMA_10',))
    df.ta.ema(length=20, append=True, col_names=('EMA_20',))
    df.ta.rsi(length=14, append=True, col_names=('RSI_14',))

    # The first few rows will have NaN values, so we fill them forward
    df.ffill(inplace=True)
    df.dropna(inplace=True) # Drop any remaining NaNs at the beginning

    # We need the dates from the processed dataframe to align with sequences
    processed_dates = df.index

    # --- Split the samples before anything is scaled ---
    # Sample i reads rows i .. i + n_steps - 1 and predicts the closes of
    # rows i + n_steps .. i + n_steps + lookup_step - 1.
    n_samples = len(df) - n_steps - lookup_step + 1
    gap = lookup_step - 1
    train, validation, test = chronological_split(
        n_samples, test_size=test_size, validation_size=validation_size,
        gap=gap, leftover=split_leftover)

    # --- Fit every scaler on the training rows only ---
    scaler_fit_rows = train.stop + n_steps + lookup_step - 1
    scalers = {}
    for col in feature_columns:
        scaler = MinMaxScaler()
        scaler.fit(df[[col]].iloc[:scaler_fit_rows])
        df[col] = scaler.transform(df[[col]])
        scalers[col] = scaler
    result['scalers'] = scalers

    # --- Build the sequences ---
    feature_values = df[feature_columns].values
    close_values = df['Close'].values
    X = np.array([feature_values[i: i + n_steps] for i in range(n_samples)])
    y = np.array([close_values[i + n_steps: i + n_steps + lookup_step]
                  for i in range(n_samples)])
    # Every target day of every sample, shape (samples, lookup_step).
    sample_target_dates = np.array([
        processed_dates[i + n_steps: i + n_steps + lookup_step].values
        for i in range(n_samples)])

    for name, part in (("train", train), ("val", validation), ("test", test)):
        result[f"X_{name}"] = X[part.start:part.stop]
        result[f"y_{name}"] = y[part.start:part.stop]

    # The date of each test sample's FIRST target day (used by the plots).
    # Kept as pandas Timestamps, as before P3: the plots mix these with
    # other Timestamps.
    result["test_dates"] = np.array(
        [processed_dates[i + n_steps] for i in test])
    result["sample_target_dates"] = sample_target_dates
    result["split"] = {"train": (train.start, train.stop),
                       "validation": (validation.start, validation.stop),
                       "test": (test.start, test.stop)}
    result["gap"] = gap
    result["scaler_fit_rows"] = scaler_fit_rows
    result["rows_used"] = len(df)
    result["first_row_date"] = processed_dates[0]

    return result
