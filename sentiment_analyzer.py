"""
Sentiment Analysis Module

This module implements multiple sentiment analysis tools and compares their
performance on financial news text. It complements the Alpha Vantage sentiment
scores with additional analysis methods.

Supported Tools:
- VADER (Valence Aware Dictionary and sEntiment Reasoner)
- TextBlob (Simple rule-based sentiment)
- FinBERT (Financial domain-specific BERT model)

Task 2: Sentiment Analysis (5 marks)
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Sentiment analysis libraries
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("Warning: vaderSentiment not installed. Run: pip install vaderSentiment")

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    print("Warning: textblob not installed. Run: pip install textblob")

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    FINBERT_AVAILABLE = True
except ImportError:
    FINBERT_AVAILABLE = False
    print("Warning: transformers/torch not installed. Run: pip install transformers torch")


class SentimentAnalyzer:
    """
    Multi-tool sentiment analyzer for financial news text.
    """
    
    def __init__(self, enable_finbert: bool = False):
        """
        Initialize sentiment analysis tools.
        
        Args:
            enable_finbert: Whether to load FinBERT (slower but more accurate)
        """
        self.tools_loaded = {}
        
        # Initialize VADER
        if VADER_AVAILABLE:
            self.vader = SentimentIntensityAnalyzer()
            self.tools_loaded['vader'] = True
            print("✓ VADER initialized")
        else:
            self.tools_loaded['vader'] = False
            print("✗ VADER not available")
        
        # Initialize TextBlob
        if TEXTBLOB_AVAILABLE:
            self.tools_loaded['textblob'] = True
            print("✓ TextBlob initialized")
        else:
            self.tools_loaded['textblob'] = False
            print("✗ TextBlob not available")
        
        # Initialize FinBERT (optional - large model)
        if enable_finbert and FINBERT_AVAILABLE:
            try:
                print("Loading FinBERT model (this may take a minute)...")
                self.finbert_tokenizer = AutoTokenizer.from_pretrained(
                    "ProsusAI/finbert"
                )
                self.finbert_model = AutoModelForSequenceClassification.from_pretrained(
                    "ProsusAI/finbert"
                )
                self.finbert_model.eval()
                self.tools_loaded['finbert'] = True
                print("✓ FinBERT initialized")
            except Exception as e:
                print(f"✗ FinBERT initialization failed: {e}")
                self.tools_loaded['finbert'] = False
        else:
            self.tools_loaded['finbert'] = False
            if not FINBERT_AVAILABLE:
                print("✗ FinBERT not available (transformers/torch not installed)")
    
    def analyze_vader(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER.
        
        VADER is specifically tuned for social media and works well with
        short texts, emoticons, and informal language.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with compound, positive, negative, neutral scores
        """
        if not self.tools_loaded.get('vader', False):
            return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 1.0}
        
        scores = self.vader.polarity_scores(text)
        return scores
    
    def analyze_textblob(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob.
        
        TextBlob provides polarity (-1 to 1) and subjectivity (0 to 1).
        Good for general sentiment but not financial-specific.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with polarity and subjectivity scores
        """
        if not self.tools_loaded.get('textblob', False):
            return {'polarity': 0.0, 'subjectivity': 0.5}
        
        blob = TextBlob(text)
        return {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity
        }
    
    def analyze_finbert(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using FinBERT.
        
        FinBERT is a BERT model fine-tuned on financial text.
        Most accurate for financial news but slower.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with positive, negative, neutral probabilities and score
        """
        if not self.tools_loaded.get('finbert', False):
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34, 'score': 0.0}
        
        try:
            # Tokenize
            inputs = self.finbert_tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512,
                padding=True
            )
            
            # Get predictions
            with torch.no_grad():
                outputs = self.finbert_model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # FinBERT outputs: [positive, negative, neutral]
            probs = predictions[0].tolist()
            
            # Calculate compound score: positive - negative
            score = probs[0] - probs[1]
            
            return {
                'positive': probs[0],
                'negative': probs[1],
                'neutral': probs[2],
                'score': score
            }
        except Exception as e:
            print(f"FinBERT analysis error: {e}")
            return {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34, 'score': 0.0}
    
    def analyze_text(
        self, 
        text: str, 
        tools: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Analyze text with multiple sentiment tools.
        
        Args:
            text: Input text to analyze
            tools: List of tools to use. If None, uses all available.
                   Options: ['vader', 'textblob', 'finbert']
        
        Returns:
            Dictionary with results from each tool
        """
        if tools is None:
            tools = [t for t, available in self.tools_loaded.items() if available]
        
        results = {}
        
        if 'vader' in tools and self.tools_loaded.get('vader', False):
            results['vader'] = self.analyze_vader(text)
        
        if 'textblob' in tools and self.tools_loaded.get('textblob', False):
            results['textblob'] = self.analyze_textblob(text)
        
        if 'finbert' in tools and self.tools_loaded.get('finbert', False):
            results['finbert'] = self.analyze_finbert(text)
        
        return results
    
    def analyze_dataframe(
        self, 
        df: pd.DataFrame, 
        text_column: str = 'title',
        summary_column: Optional[str] = 'summary',
        tools: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Analyze sentiment for all rows in a DataFrame.
        
        Args:
            df: DataFrame with news articles
            text_column: Column containing the main text (e.g., 'title')
            summary_column: Optional column with longer text
            tools: List of tools to use
            
        Returns:
            DataFrame with additional sentiment columns
        """
        print(f"Analyzing sentiment for {len(df)} articles...")
        
        if tools is None:
            tools = [t for t, available in self.tools_loaded.items() if available]
        
        df_copy = df.copy()
        
        # Initialize result columns
        if 'vader' in tools:
            df_copy['vader_compound'] = 0.0
            df_copy['vader_pos'] = 0.0
            df_copy['vader_neg'] = 0.0
            df_copy['vader_neu'] = 0.0
        
        if 'textblob' in tools:
            df_copy['textblob_polarity'] = 0.0
            df_copy['textblob_subjectivity'] = 0.0
        
        if 'finbert' in tools:
            df_copy['finbert_score'] = 0.0
            df_copy['finbert_positive'] = 0.0
            df_copy['finbert_negative'] = 0.0
            df_copy['finbert_neutral'] = 0.0
        
        # Analyze each row
        for idx, row in df_copy.iterrows():
            # Combine title and summary for richer analysis
            text = str(row[text_column])
            if summary_column and summary_column in df_copy.columns:
                summary = str(row[summary_column])
                if summary and summary != 'nan':
                    text = f"{text}. {summary}"
            
            # Get sentiment scores
            results = self.analyze_text(text, tools)
            
            # Store results
            if 'vader' in results:
                df_copy.at[idx, 'vader_compound'] = results['vader']['compound']
                df_copy.at[idx, 'vader_pos'] = results['vader']['pos']
                df_copy.at[idx, 'vader_neg'] = results['vader']['neg']
                df_copy.at[idx, 'vader_neu'] = results['vader']['neu']
            
            if 'textblob' in results:
                df_copy.at[idx, 'textblob_polarity'] = results['textblob']['polarity']
                df_copy.at[idx, 'textblob_subjectivity'] = results['textblob']['subjectivity']
            
            if 'finbert' in results:
                df_copy.at[idx, 'finbert_score'] = results['finbert']['score']
                df_copy.at[idx, 'finbert_positive'] = results['finbert']['positive']
                df_copy.at[idx, 'finbert_negative'] = results['finbert']['negative']
                df_copy.at[idx, 'finbert_neutral'] = results['finbert']['neutral']
            
            # Progress indicator
            if (idx + 1) % 50 == 0:
                print(f"  Processed {idx + 1}/{len(df_copy)} articles...")
        
        print(f"✓ Sentiment analysis complete for {len(df_copy)} articles")
        
        return df_copy
    
    def compare_tools(
        self, 
        df: pd.DataFrame, 
        alphavantage_column: str = 'sentiment_score'
    ) -> pd.DataFrame:
        """
        Compare sentiment scores from different tools.
        
        Args:
            df: DataFrame with sentiment scores from multiple tools
            alphavantage_column: Column name for Alpha Vantage sentiment
            
        Returns:
            DataFrame with correlation analysis
        """
        print("\n" + "="*70)
        print("SENTIMENT TOOL COMPARISON")
        print("="*70)
        
        # Collect all sentiment columns
        sentiment_columns = []
        
        if alphavantage_column in df.columns:
            sentiment_columns.append(alphavantage_column)
        
        if 'vader_compound' in df.columns:
            sentiment_columns.append('vader_compound')
        
        if 'textblob_polarity' in df.columns:
            sentiment_columns.append('textblob_polarity')
        
        if 'finbert_score' in df.columns:
            sentiment_columns.append('finbert_score')
        
        if len(sentiment_columns) < 2:
            print("Not enough sentiment scores to compare.")
            return pd.DataFrame()
        
        # Calculate correlations
        print("\nCorrelation Matrix:")
        print("-" * 70)
        correlation_matrix = df[sentiment_columns].corr()
        print(correlation_matrix.round(3))
        
        # Summary statistics
        print("\nSummary Statistics:")
        print("-" * 70)
        print(df[sentiment_columns].describe().round(3))
        
        # Agreement analysis
        print("\nSentiment Agreement Analysis:")
        print("-" * 70)
        
        # Count how often tools agree on positive/negative
        if len(sentiment_columns) >= 2:
            # Classify as positive (>0.1), negative (<-0.1), or neutral
            for col in sentiment_columns:
                df[f'{col}_class'] = pd.cut(
                    df[col], 
                    bins=[-float('inf'), -0.1, 0.1, float('inf')],
                    labels=['Negative', 'Neutral', 'Positive']
                )
            
            # Check agreement between first two tools
            col1 = f'{sentiment_columns[0]}_class'
            col2 = f'{sentiment_columns[1]}_class'
            
            agreement = (df[col1] == df[col2]).sum() / len(df) * 100
            print(f"Agreement between {sentiment_columns[0]} and {sentiment_columns[1]}: {agreement:.1f}%")
        
        return correlation_matrix
    
    def aggregate_multi_tool_sentiment(
        self,
        df: pd.DataFrame,
        date_column: str = 'date'
    ) -> pd.DataFrame:
        """
        Aggregate sentiment scores from multiple tools to daily level.
        
        Args:
            df: DataFrame with sentiment scores
            date_column: Column containing dates
            
        Returns:
            DataFrame with daily aggregated multi-tool sentiment
        """
        print("\nAggregating multi-tool sentiment to daily level...")
        
        df_copy = df.copy()
        df_copy[date_column] = pd.to_datetime(df_copy[date_column])
        
        # Aggregation dictionary
        agg_dict = {}
        
        # Alpha Vantage
        if 'sentiment_score' in df_copy.columns:
            agg_dict['sentiment_score'] = ['mean', 'std', 'count']
        
        # VADER
        if 'vader_compound' in df_copy.columns:
            agg_dict['vader_compound'] = ['mean', 'std']
        
        # TextBlob
        if 'textblob_polarity' in df_copy.columns:
            agg_dict['textblob_polarity'] = ['mean', 'std']
        
        # FinBERT
        if 'finbert_score' in df_copy.columns:
            agg_dict['finbert_score'] = ['mean', 'std']
        
        # Group by date and aggregate
        daily = df_copy.groupby(date_column).agg(agg_dict).reset_index()
        
        # Flatten column names
        daily.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                         for col in daily.columns.values]
        
        # Calculate ensemble score (average of available tools)
        ensemble_cols = []
        if 'vader_compound_mean' in daily.columns:
            ensemble_cols.append('vader_compound_mean')
        if 'textblob_polarity_mean' in daily.columns:
            ensemble_cols.append('textblob_polarity_mean')
        if 'finbert_score_mean' in daily.columns:
            ensemble_cols.append('finbert_score_mean')
        if 'sentiment_score_mean' in daily.columns:
            ensemble_cols.append('sentiment_score_mean')
        
        if ensemble_cols:
            daily['ensemble_sentiment'] = daily[ensemble_cols].mean(axis=1)
            daily['ensemble_sentiment_std'] = daily[ensemble_cols].std(axis=1)
        
        print(f"✓ Aggregated to {len(daily)} days with multi-tool sentiment")
        
        return daily


def validate_sentiment_with_price_movement(
    sentiment_df: pd.DataFrame,
    stock_df: pd.DataFrame,
    sentiment_column: str = 'sentiment_score_mean',
    lag_days: int = 1
) -> Dict[str, float]:
    """
    Validate sentiment scores by checking correlation with next-day price movement.
    
    Args:
        sentiment_df: DataFrame with daily sentiment
        stock_df: DataFrame with stock prices
        sentiment_column: Column to validate
        lag_days: How many days ahead to check price movement
        
    Returns:
        Dictionary with validation metrics
    """
    print(f"\nValidating {sentiment_column} against price movements...")
    
    # Merge sentiment with stock data
    merged = pd.merge(
        sentiment_df,
        stock_df[['Date', 'Close']],
        left_on='date',
        right_on='Date',
        how='inner'
    )
    
    if len(merged) == 0:
        print("✗ No overlapping dates found")
        return {}
    
    # Calculate next-day price change
    merged['price_change'] = merged['Close'].pct_change(lag_days).shift(-lag_days)
    
    # Remove NaN
    merged = merged.dropna(subset=[sentiment_column, 'price_change'])
    
    # Calculate correlation
    correlation = merged[sentiment_column].corr(merged['price_change'])
    
    # Directional accuracy (do positive sentiment and positive returns align?)
    merged['sentiment_positive'] = merged[sentiment_column] > 0
    merged['price_up'] = merged['price_change'] > 0
    
    directional_accuracy = (merged['sentiment_positive'] == merged['price_up']).mean()
    
    print(f"  Correlation with {lag_days}-day price change: {correlation:.4f}")
    print(f"  Directional accuracy: {directional_accuracy*100:.2f}%")
    
    return {
        'correlation': correlation,
        'directional_accuracy': directional_accuracy,
        'sample_size': len(merged)
    }


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("SENTIMENT ANALYSIS MODULE - TEST")
    print("="*70)
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer(enable_finbert=False)  # Set True to use FinBERT
    
    # Test with sample financial news
    sample_texts = [
        "ANZ reports strong Q1 earnings, beating analyst expectations",
        "Banking sector faces challenges amid economic downturn",
        "ANZ maintains steady performance despite market volatility"
    ]
    
    print("\nTesting sentiment analysis on sample texts:")
    print("-"*70)
    
    for i, text in enumerate(sample_texts, 1):
        print(f"\n{i}. \"{text}\"")
        results = analyzer.analyze_text(text)
        
        for tool, scores in results.items():
            print(f"   {tool.upper()}: {scores}")
    
    print("\n" + "="*70)
    print("Test complete! Ready to analyze real news data.")
    print("="*70)