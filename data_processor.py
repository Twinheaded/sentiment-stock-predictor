import os
import numpy as np
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from collections import deque

def load_and_process_data(
    ticker,
    start_date,
    end_date,
    n_steps=50,
    feature_columns=['Open', 'High', 'Low', 'Close', 'Volume'],
    test_size=0.2,
    split_by_date=True,
    shuffle=True,
    lookup_step=1
):

    # Define the folder name for our data cache
    cache_folder = "data_cache"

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

    # Prepare result dictionary and handle missing values
    result = {'df': df.copy()}

    # Calculate technical indicators using pandas_ta
    df['Return'] = df['Close'].pct_change()
    df.ta.sma(length=10, append=True, col_names=('SMA_10',))
    df.ta.ema(length=20, append=True, col_names=('EMA_20',))
    df.ta.rsi(length=14, append=True, col_names=('RSI_14',))
    
    # The first few rows will have NaN values, so we fill them forward
    df.ffill(inplace=True)
    df.dropna(inplace=True) # Drop any remaining NaNs at the beginning

    # Scale features and store scalers
    scalers = {}
    for col in feature_columns:
        scaler = MinMaxScaler()
        df[col] = scaler.fit_transform(df[[col]])
        scalers[col] = scaler
    result['scalers'] = scalers
    
    # Create sequences of data for the LSTM model
    sequence_data = []
    
    # Iterate over the dataframe to create sequences
    for i in range(len(df) - n_steps - lookup_step + 1):
        # The input sequence is the data for the last 'n_steps' days
        input_sequence = df[feature_columns].iloc[i: i + n_steps].values
        
        # The target is a sequence of the next 'lookup_step' closing prices
        target_sequence = df['Close'].iloc[i + n_steps: i + n_steps + lookup_step].values
        
        sequence_data.append((input_sequence, target_sequence))

    # Convert to numpy arrays
    X, y = [], []
    for seq, target in sequence_data:
        X.append(seq)
        y.append(target)
    X = np.array(X)
    y = np.array(y)

    # Split data into training and testing sets
    if split_by_date:
        train_samples = int((1 - test_size) * len(X))
        result["X_train"] = X[:train_samples]
        result["y_train"] = y[:train_samples]
        result["X_test"]  = X[train_samples:]
        result["y_test"]  = y[train_samples:]
    else:
        result["X_train"], result["X_test"], result["y_train"], result["y_test"] = train_test_split(
            X, y, test_size=test_size, shuffle=shuffle
        )

    return result