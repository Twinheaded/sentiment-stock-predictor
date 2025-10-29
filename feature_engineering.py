"""
Feature Engineering Module

This module combines sentiment features with technical indicators to create
a comprehensive feature set for binary classification (price up/down prediction).

Task 3: Feature Engineering & Modeling (5 marks)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class StockFeatureEngineer:
    """
    Feature engineering for stock price prediction with sentiment.
    """
    
    def __init__(self, target_column: str = 'Close', prediction_horizon: int = 1):
        """
        Initialize the feature engineer.
        
        Args:
            target_column: Column to predict (usually 'Close')
            prediction_horizon: Days ahead to predict (1 = next day)
        """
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
        
        Args:
            df: DataFrame with price data
            method: 'return' (>0% return) or 'threshold' (>threshold% return)
            
        Returns:
            DataFrame with binary target column
        """
        print(f"Creating binary target (prediction horizon: {self.prediction_horizon} day(s))...")
        
        df_copy = df.copy()
        
        # Calculate future return
        df_copy['future_close'] = df_copy[self.target_column].shift(-self.prediction_horizon)
        df_copy['future_return'] = (df_copy['future_close'] - df_copy[self.target_column]) / df_copy[self.target_column]
        
        # Create binary target: 1 if price goes up, 0 if down
        if method == 'return':
            df_copy['target'] = (df_copy['future_return'] > 0).astype(int)
        elif method == 'threshold':
            threshold = 0.005  # 0.5% threshold
            df_copy['target'] = (df_copy['future_return'] > threshold).astype(int)
        
        # Remove rows with NaN target (last prediction_horizon rows)
        valid_rows = df_copy['target'].notna().sum()
        df_copy = df_copy.dropna(subset=['target'])
        
        # Class distribution
        class_dist = df_copy['target'].value_counts()
        print(f"✓ Target created: {len(df_copy)} samples")
        print(f"  Class 0 (Down): {class_dist.get(0, 0)} ({class_dist.get(0, 0)/len(df_copy)*100:.1f}%)")
        print(f"  Class 1 (Up):   {class_dist.get(1, 0)} ({class_dist.get(1, 0)/len(df_copy)*100:.1f}%)")
        
        return df_copy
    
    def add_technical_indicators(
        self, 
        df: pd.DataFrame,
        existing_indicators: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Add or use existing technical indicators.
        
        Args:
            df: DataFrame with OHLCV data
            existing_indicators: List of indicator columns already present
            
        Returns:
            DataFrame with technical indicators
        """
        print("Adding/verifying technical indicators...")
        
        df_copy = df.copy()
        
        # Check if indicators already exist (from data_processor.py)
        if existing_indicators:
            missing = [ind for ind in existing_indicators if ind not in df_copy.columns]
            if missing:
                print(f"  ⚠️  Missing indicators: {missing}")
            else:
                print(f"  ✓ Using existing indicators: {existing_indicators}")
                return df_copy
        
        # Calculate additional indicators if needed
        if 'Return' not in df_copy.columns:
            df_copy['Return'] = df_copy[self.target_column].pct_change()
        
        if 'SMA_10' not in df_copy.columns:
            df_copy['SMA_10'] = df_copy[self.target_column].rolling(window=10).mean()
        
        if 'EMA_20' not in df_copy.columns:
            df_copy['EMA_20'] = df_copy[self.target_column].ewm(span=20, adjust=False).mean()
        
        # Add volatility
        if 'Volatility_10' not in df_copy.columns:
            df_copy['Volatility_10'] = df_copy['Return'].rolling(window=10).std()
        
        # Add momentum indicators
        if 'Momentum_5' not in df_copy.columns:
            df_copy['Momentum_5'] = df_copy[self.target_column] - df_copy[self.target_column].shift(5)
        
        # Add price position relative to moving averages
        if 'Price_SMA_Ratio' not in df_copy.columns:
            df_copy['Price_SMA_Ratio'] = df_copy[self.target_column] / df_copy['SMA_10']
        
        print(f"  ✓ Technical indicators ready")
        
        return df_copy
    
    def add_lagged_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int] = [1, 2, 3, 5]
    ) -> pd.DataFrame:
        """
        Add lagged versions of features.
        
        Args:
            df: DataFrame
            columns: Columns to lag
            lags: List of lag periods
            
        Returns:
            DataFrame with lagged features
        """
        print(f"Adding lagged features (lags: {lags})...")
        
        df_copy = df.copy()
        
        for col in columns:
            if col in df_copy.columns:
                for lag in lags:
                    df_copy[f'{col}_lag_{lag}'] = df_copy[col].shift(lag)
        
        print(f"  ✓ Added {len(columns) * len(lags)} lagged features")
        
        return df_copy
    
    def add_sentiment_interaction_features(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Create interaction features between sentiment and price indicators.
        
        Args:
            df: DataFrame with sentiment and technical features
            
        Returns:
            DataFrame with interaction features
        """
        print("Creating sentiment interaction features...")
        
        df_copy = df.copy()
        
        # Sentiment × Volatility (high sentiment + high volatility = strong signal?)
        if 'ensemble_sentiment' in df_copy.columns and 'Volatility_10' in df_copy.columns:
            df_copy['sentiment_volatility'] = df_copy['ensemble_sentiment'] * df_copy['Volatility_10']
        
        # Sentiment × Volume (sentiment + high volume = stronger signal)
        if 'ensemble_sentiment' in df_copy.columns and 'Volume' in df_copy.columns:
            df_copy['sentiment_volume'] = df_copy['ensemble_sentiment'] * np.log1p(df_copy['Volume'])
        
        # Sentiment × Momentum
        if 'ensemble_sentiment' in df_copy.columns and 'Momentum_5' in df_copy.columns:
            df_copy['sentiment_momentum'] = df_copy['ensemble_sentiment'] * df_copy['Momentum_5']
        
        # Sentiment × Return
        if 'ensemble_sentiment' in df_copy.columns and 'Return' in df_copy.columns:
            df_copy['sentiment_return'] = df_copy['ensemble_sentiment'] * df_copy['Return']
        
        # Sentiment agreement (low std = high agreement)
        if 'ensemble_sentiment_std' in df_copy.columns:
            df_copy['sentiment_agreement'] = 1 / (df_copy['ensemble_sentiment_std'] + 0.01)
        
        print(f"  ✓ Interaction features created")
        
        return df_copy
    
    def select_features(
        self,
        df: pd.DataFrame,
        feature_groups: Optional[Dict[str, List[str]]] = None
    ) -> Tuple[List[str], pd.DataFrame]:
        """
        Select relevant features for modeling.
        
        Args:
            df: DataFrame with all features
            feature_groups: Optional dict of feature groups to include
            
        Returns:
            Tuple of (feature_columns, cleaned_df)
        """
        print("Selecting features for modeling...")
        
        df_copy = df.copy()
        
        # Default feature groups if not specified
        if feature_groups is None:
            feature_groups = {
                'price': ['Open', 'High', 'Low', 'Close', 'Volume'],
                'technical': ['Return', 'SMA_10', 'EMA_20', 'RSI_14', 
                             'Volatility_10', 'Momentum_5', 'Price_SMA_Ratio'],
                'sentiment': ['sentiment_mean', 'sentiment_std', 'news_volume',
                             'vader_compound_mean', 'textblob_polarity_mean',
                             'finbert_score_mean', 'ensemble_sentiment',
                             'ensemble_sentiment_std'],
                'interactions': ['sentiment_volatility', 'sentiment_volume',
                               'sentiment_momentum', 'sentiment_return',
                               'sentiment_agreement']
            }
        
        # Collect all feature columns that exist in the dataframe
        feature_columns = []
        for group_name, columns in feature_groups.items():
            existing = [col for col in columns if col in df_copy.columns]
            feature_columns.extend(existing)
            print(f"  {group_name}: {len(existing)}/{len(columns)} features available")
        
        # Add lagged features
        lagged_cols = [col for col in df_copy.columns if '_lag_' in col]
        feature_columns.extend(lagged_cols)
        print(f"  lagged: {len(lagged_cols)} features")
        
        # Remove duplicates
        feature_columns = list(set(feature_columns))
        
        # Remove rows with NaN in features or target
        required_cols = feature_columns + ['target']
        df_clean = df_copy[required_cols].dropna()
        
        print(f"\n✓ Selected {len(feature_columns)} features")
        print(f"✓ Clean dataset: {len(df_clean)} samples")
        
        return feature_columns, df_clean
    
    def scale_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        method: str = 'standard'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Scale features using fitted scaler.
        
        Args:
            X_train: Training features
            X_test: Test features
            method: 'standard' or 'robust'
            
        Returns:
            Tuple of (X_train_scaled, X_test_scaled)
        """
        print(f"Scaling features using {method} scaler...")
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"  ✓ Features scaled")
        
        return X_train_scaled, X_test_scaled
    
    def prepare_modeling_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        validation_size: float = 0.1,
        scale: bool = True,
        random_state: int = 42
    ) -> Dict[str, np.ndarray]:
        """
        Complete pipeline: create target, select features, split, and scale.
        
        Args:
            df: DataFrame with merged stock and sentiment data
            test_size: Proportion for test set
            validation_size: Proportion for validation set (from training)
            scale: Whether to scale features
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary with train/val/test splits
        """
        print("="*70)
        print("PREPARING DATA FOR MODELING")
        print("="*70)
        
        # Step 1: Create binary target
        df_with_target = self.create_binary_target(df)
        
        # Step 2: Add technical indicators
        df_with_tech = self.add_technical_indicators(
            df_with_target,
            existing_indicators=['Return', 'SMA_10', 'EMA_20', 'RSI_14']
        )
        
        # Step 3: Add interaction features
        df_with_interactions = self.add_sentiment_interaction_features(df_with_tech)
        
        # Step 4: Add lagged features for key variables
        lag_columns = ['ensemble_sentiment', 'Return', 'Volatility_10', 'news_volume']
        lag_columns = [col for col in lag_columns if col in df_with_interactions.columns]
        df_with_lags = self.add_lagged_features(
            df_with_interactions,
            columns=lag_columns,
            lags=[1, 2, 3]
        )
        
        # Step 5: Select features
        feature_columns, df_clean = self.select_features(df_with_lags)
        self.feature_columns = feature_columns
        
        # Step 6: Split data
        print("\nSplitting data...")
        X = df_clean[feature_columns]
        y = df_clean['target']
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        # Second split: train vs validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=y_temp
        )
        
        print(f"  Train set: {len(X_train)} samples ({len(X_train)/len(df_clean)*100:.1f}%)")
        print(f"  Val set:   {len(X_val)} samples ({len(X_val)/len(df_clean)*100:.1f}%)")
        print(f"  Test set:  {len(X_test)} samples ({len(X_test)/len(df_clean)*100:.1f}%)")
        
        # Class distribution
        print("\n  Class distribution:")
        print(f"    Train - Up: {y_train.sum()}/{len(y_train)} ({y_train.mean()*100:.1f}%)")
        print(f"    Val   - Up: {y_val.sum()}/{len(y_val)} ({y_val.mean()*100:.1f}%)")
        print(f"    Test  - Up: {y_test.sum()}/{len(y_test)} ({y_test.mean()*100:.1f}%)")
        
        # Step 7: Scale features
        if scale:
            X_train_scaled, X_val_scaled = self.scale_features(X_train, X_val)
            _, X_test_scaled = self.scale_features(
                pd.DataFrame(X_train_scaled, columns=feature_columns),
                X_test
            )
        else:
            X_train_scaled = X_train.values
            X_val_scaled = X_val.values
            X_test_scaled = X_test.values
        
        print("\n" + "="*70)
        print("✓ DATA PREPARATION COMPLETE")
        print("="*70)
        
        return {
            'X_train': X_train_scaled,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train.values,
            'y_val': y_val.values,
            'y_test': y_test.values,
            'feature_names': feature_columns,
            'scaler': self.scaler
        }


def load_and_merge_data(
    stock_file: str,
    sentiment_file: str
) -> pd.DataFrame:
    """
    Load and merge stock data with sentiment data.
    
    Args:
        stock_file: Path to stock price CSV
        sentiment_file: Path to sentiment CSV (from Task 2)
        
    Returns:
        Merged DataFrame
    """
    print("Loading and merging data...")
    
    # Load stock data
    stock_df = pd.read_csv(stock_file, parse_dates=['Date'])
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
    
    # Drop duplicate date column
    if 'date' in merged_df.columns:
        merged_df = merged_df.drop('date', axis=1)
    
    print(f"  ✓ Merged data: {len(merged_df)} rows")
    print(f"  Date range: {merged_df['Date'].min()} to {merged_df['Date'].max()}")
    
    return merged_df


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("FEATURE ENGINEERING MODULE - TEST")
    print("="*70)
    
    # Example: Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    
    sample_df = pd.DataFrame({
        'Date': dates,
        'Open': 100 + np.cumsum(np.random.randn(100) * 0.5),
        'High': 101 + np.cumsum(np.random.randn(100) * 0.5),
        'Low': 99 + np.cumsum(np.random.randn(100) * 0.5),
        'Close': 100 + np.cumsum(np.random.randn(100) * 0.5),
        'Volume': np.random.randint(1000000, 5000000, 100),
        'Return': np.random.randn(100) * 0.02,
        'SMA_10': 100 + np.random.randn(100) * 2,
        'EMA_20': 100 + np.random.randn(100) * 2,
        'RSI_14': np.random.uniform(30, 70, 100),
        'ensemble_sentiment': np.random.randn(100) * 0.2,
        'ensemble_sentiment_std': np.random.uniform(0.1, 0.3, 100),
        'news_volume': np.random.randint(0, 10, 100)
    })
    
    # Initialize feature engineer
    engineer = StockFeatureEngineer(prediction_horizon=1)
    
    # Prepare data
    data = engineer.prepare_modeling_data(
        sample_df,
        test_size=0.2,
        validation_size=0.1,
        scale=True
    )
    
    print(f"\n✓ Feature engineering test complete!")
    print(f"  Features: {len(data['feature_names'])}")
    print(f"  Train samples: {len(data['X_train'])}")
    print(f"  Validation samples: {len(data['X_val'])}")
    print(f"  Test samples: {len(data['X_test'])}")