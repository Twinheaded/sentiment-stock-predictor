"""
Feature Engineering Module (Modified for Task C.7 Pipeline)

This module combines sentiment features with technical indicators to create
a comprehensive feature set for binary classification (price up/down prediction).
"""

import yfinance as yf
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional, Dict
import warnings

warnings.filterwarnings('ignore')


# --- NEW FUNCTION: To fetch and cache stock data ---
def fetch_stock_data(
    ticker: str, start_date: str, end_date: str, cache_file: str
) -> pd.DataFrame:
    """
    Fetches stock data from yfinance and caches it locally.
    """
    
    # Define dtypes for loading from CSV to prevent this exact string error.
    # We force the price columns to be 'float64'.
    ohlc_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close']
    dtype_map = {col: 'float64' for col in ohlc_cols}
    dtype_map['Volume'] = 'float64' # Use float for volume to handle potential NaNs
    
    if os.path.exists(cache_file):
        print(f"Loading stock data from cache: {cache_file}")
        df = pd.read_csv(cache_file, parse_dates=['Date'])
        

        if isinstance(df.columns, pd.MultiIndex):
            print("  Flattening MultiIndex columns from cache...")
            df.columns = df.columns.get_level_values(0)


    else:
        print(f"Downloading stock data for {ticker} from yfinance...")
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)

        if df.empty:
            raise ValueError(f"No data returned from yfinance for ticker {ticker}")
        
        # --- FIX 2: Flatten MultiIndex columns from download ---
        if isinstance(df.columns, pd.MultiIndex):
            print("  Flattening MultiIndex columns from download...")
            df.columns = df.columns.get_level_values(0)
        # --- END FIX 2 ---

        df = df.reset_index()  # Ensure 'Date' is a column
        df.to_csv(cache_file, index=False)
        print(f"Saved stock data to cache: {cache_file}")
    
    return df


# --- MODIFIED FUNCTION: To use fetch_stock_data ---
def load_and_merge_data(
    stock_ticker: str,
    start_date: str,
    end_date: str,
    stock_cache_file: str,
    sentiment_file: str,
) -> pd.DataFrame:
    """
    Load and merge stock data with sentiment data.
    """
    # Load stock data (from cache or yfinance)
    stock_df = fetch_stock_data(
        stock_ticker, start_date, end_date, stock_cache_file
    )
    print(f"  ✓ Loaded stock data: {len(stock_df)} rows")

    # Load sentiment data
    sentiment_df = pd.read_csv(sentiment_file)
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
    print(f"  ✓ Loaded sentiment data: {len(sentiment_df)} rows")

    # Merge on date
    merged_df = pd.merge(
        stock_df,
        sentiment_df,
        left_on='Date',
        right_on='date',
        how='inner'  # Only keep dates with both stock and sentiment data
    )

    if 'date' in merged_df.columns:
        merged_df = merged_df.drop('date', axis=1)

    print(f"  ✓ Merged data: {len(merged_df)} rows")
    return merged_df


class StockFeatureEngineer:
    """
    Feature engineering for stock price prediction with sentiment.
    """
    
    def __init__(self, target_column: str = 'Close', prediction_horizon: int = 1):
        self.target_column = target_column
        self.prediction_horizon = prediction_horizon
        self.scaler = None
        self.feature_columns = None
        
    def create_binary_target(
        self, 
        df: pd.DataFrame,
        method: str = 'return'
    ) -> pd.DataFrame:
        """
        Create binary classification target.
        """
        print(f"Creating binary target (prediction horizon: {self.prediction_horizon} day(s))...")
        df_copy = df.copy()
        
        df_copy['future_close'] = df_copy[self.target_column].shift(-self.prediction_horizon)
        df_copy['future_return'] = (df_copy['future_close'] - df_copy[self.target_column]) / df_copy[self.target_column]
        
        df_copy['target'] = (df_copy['future_return'] > 0).astype(int)
        
        df_copy = df_copy.dropna(subset=['target'])
        
        class_dist = df_copy['target'].value_counts(normalize=True) * 100
        print(f"✓ Target created: {len(df_copy)} samples")
        print(f"  Class 0 (Down/Same): {class_dist.get(0, 0):.1f}%")
        print(f"  Class 1 (Up):   {class_dist.get(1, 0):.1f}%")
        
        return df_copy
    
    def add_technical_indicators(
        self, 
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Add technical indicators.
        """
        print("Adding technical indicators...")
        df_copy = df.copy()
        
        df_copy['Return'] = df_copy[self.target_column].pct_change()
        df_copy['SMA_10'] = df_copy[self.target_column].rolling(window=10).mean()
        df_copy['EMA_20'] = df_copy[self.target_column].ewm(span=20, adjust=False).mean()
        df_copy['Volatility_10'] = df_copy['Return'].rolling(window=10).std()
        df_copy['Momentum_5'] = df_copy[self.target_column] - df_copy[self.target_column].shift(5)
        df_copy['Price_SMA_Ratio'] = df_copy[self.target_column] / df_copy['SMA_10']
        
        try:
            import pandas_ta as ta
            df_copy.ta.rsi(length=14, append=True, col_names=('RSI_14',))
        except ImportError:
            print("  ⚠️  pandas_ta not installed, skipping RSI_14.")

        return df_copy
    
    def add_lagged_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int] = [1, 2, 3]
    ) -> pd.DataFrame:
        """
        Add lagged versions of features.
        """
        print(f"Adding lagged features (lags: {lags})...")
        df_copy = df.copy()
        
        for col in columns:
            if col in df_copy.columns:
                for lag in lags:
                    df_copy[f'{col}_lag_{lag}'] = df_copy[col].shift(lag)
        
        return df_copy
    
    def add_sentiment_interaction_features(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        (PDF: Independent Research Component)
        Create interaction features between sentiment and price indicators.
        """
        print("Creating sentiment interaction features...")
        df_copy = df.copy()
        
        if 'ensemble_sentiment' in df_copy.columns and 'Volatility_10' in df_copy.columns:
            df_copy['sentiment_volatility'] = df_copy['ensemble_sentiment'] * df_copy['Volatility_10']
        
        if 'ensemble_sentiment' in df_copy.columns and 'Volume' in df_copy.columns:
            # Use log(Volume) to stabilize variance
            df_copy['sentiment_volume'] = df_copy['ensemble_sentiment'] * np.log1p(df_copy['Volume'])
        
        if 'ensemble_sentiment_std' in df_copy.columns:
            # Inverse of std: 1 / (std + epsilon)
            df_copy['sentiment_agreement'] = 1 / (df_copy['ensemble_sentiment_std'] + 0.01)
        
        return df_copy
    
    def select_features(
        self,
        df: pd.DataFrame
    ) -> Tuple[List[str], pd.DataFrame]:
        """
        Select final features for modeling.
        """
        print("Selecting features for modeling...")
        df_copy = df.copy()
        
        # All columns except target and helper columns
        exclude_cols = {'target', 'Date', 'future_close', 'future_return'}
        feature_columns = [
            col for col in df_copy.columns if col not in exclude_cols
        ]
        
        # Remove columns that are all NaN (if any)
        feature_columns = df_copy[feature_columns].dropna(axis=1, how='all').columns.tolist()

        # Remove non-numeric columns (e.g., 'sentiment_label' if it exists)
        numeric_features = []
        for col in feature_columns:
            if pd.api.types.is_numeric_dtype(df_copy[col]):
                numeric_features.append(col)
        feature_columns = numeric_features

        # Ensure target is present for cleaning
        required_cols = feature_columns + ['target']
        df_clean = df_copy[required_cols].dropna()
        
        print(f"✓ Selected {len(feature_columns)} features.")
        print(f"✓ Clean dataset has {len(df_clean)} samples (after dropping NaN).")
        
        return feature_columns, df_clean
    
    def scale_features(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        X_test: pd.DataFrame,
        method: str = 'robust'
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Scale features using a fitted scaler.
        """
        print(f"Scaling features using {method} scaler...")
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        
        # Fit on training data (which is guaranteed to exist by our main.py check)
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # --- FIX: Check for empty DataFrames before transforming ---
        if X_val.shape[0] > 0:
            X_val_scaled = self.scaler.transform(X_val)
        else:
            # Create an empty array with the correct number of features
            X_val_scaled = np.array([]).reshape(0, X_train.shape[1])
            
        if X_test.shape[0] > 0:
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_test_scaled = np.array([]).reshape(0, X_train.shape[1])
        # --- END FIX ---
        
        print(f"  ✓ Features scaled.")
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def prepare_modeling_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        validation_size: float = 0.1,
        scale: bool = True
    ) -> Dict:
        """
        Complete pipeline: create target, features, split, and scale.
        """
        
        # Step 1: Create binary target
        df_with_target = self.create_binary_target(df)
        
        # Step 2: Add technical indicators
        df_with_tech = self.add_technical_indicators(df_with_target)
        
        # Step 3: Add interaction features
        df_with_interactions = self.add_sentiment_interaction_features(df_with_tech)
        
        # Step 4: Add lagged features
        lag_columns = [
            'Return', 'Volatility_10', 'ensemble_sentiment', 'news_volume'
        ]
        lag_columns = [col for col in lag_columns if col in df_with_interactions.columns]
        df_with_lags = self.add_lagged_features(
            df_with_interactions,
            columns=lag_columns,
            lags=[1, 2, 3]
        )
        
        # Step 5: Select features and drop NaN
        feature_columns, df_clean = self.select_features(df_with_lags)
        self.feature_columns = feature_columns
        
        # Step 6: Split data (chronologically)
        print("\nSplitting data chronologically...")
        X = df_clean[feature_columns]
        y = df_clean['target']
        
        n_samples = len(X)
        n_test = int(n_samples * test_size)
        n_train_val = n_samples - n_test
        n_val = int(n_train_val * validation_size)
        n_train = n_train_val - n_val
        
        X_train, y_train = X.iloc[:n_train], y.iloc[:n_train]
        X_val, y_val = X.iloc[n_train:n_train_val], y.iloc[n_train:n_train_val]
        X_test, y_test = X.iloc[n_train_val:], y.iloc[n_train_val:]
        
        print(f"  Train set: {len(X_train)} samples")
        print(f"  Val set:   {len(X_val)} samples")
        print(f"  Test set:  {len(X_test)} samples")
        
        # Step 7: Scale features
        if scale:
            X_train_s, X_val_s, X_test_s = self.scale_features(
                X_train, X_val, X_test
            )
        else:
            X_train_s, X_val_s, X_test_s = (
                X_train.values, X_val.values, X_test.values
            )
        
        return {
            'X_train': X_train_s, 'y_train': y_train.values,
            'X_val': X_val_s, 'y_val': y_val.values,
            'X_test': X_test_s, 'y_test': y_test.values,
            'feature_names': feature_columns,
            'scaler': self.scaler
        }