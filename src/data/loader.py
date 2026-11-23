import os
import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

from src.config.paths import SEQUENCE_CACHE_DIR
from src.data.splitting import chronological_split

def load_and_process_data(
    ticker,
    start_date,
    end_date,
    *,
    n_steps,
    feature_columns,
    lookup_step,
    test_size,
    validation_size,
    split_leftover,
):
    """Load the price history (cache first) and build the forecaster's data.

    See ``build_forecaster_data`` for what comes back. Every setting is
    required: the values live in configs/config.yaml, not here.
    """

    # Repo-root-anchored, not CWD-relative (see config.paths)
    cache_folder = SEQUENCE_CACHE_DIR

    # Create the folder if it doesn't already exist
    if not os.path.exists(cache_folder):
        os.makedirs(cache_folder)

    # Create a unique filename and join it with the folder path
    filename = os.path.join(cache_folder, f"{ticker}_{start_date}_{end_date}.csv")

    # Check if data is cached locally
    if os.path.exists(filename):
        print(f"Loading data from local file: {filename}")
        df = pd.read_csv(filename, index_col=0, parse_dates=True)
    else:
        # Download data if not cached
        print(f"Downloading data for {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)

        if isinstance(df.columns, pd.MultiIndex):
            # If columns are multi-level (e.g., [('Close', 'CBA.AX')]), flatten them.
            df.columns = df.columns.get_level_values(0)

        df.to_csv(filename, index_label='Date')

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
