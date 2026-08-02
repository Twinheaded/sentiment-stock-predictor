"""
Sentiment Data Collector Module

This module handles the collection of financial news data and preprocesses
it for sentiment analysis.

Supported sources:
- Alpha Vantage News & Sentiment API
"""

import os
import requests
import pandas as pd
from typing import List, Dict, Optional

from src.config.paths import NEWS_CACHE_DIR


class SentimentDataCollector:
    """
    Collects financial news data from various APIs and preprocesses it.
    """

    def __init__(self, ticker: str, cache_dir=NEWS_CACHE_DIR):
        """
        Initialize the data collector.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'IBM')
            cache_dir: Directory to cache collected data
        """
        self.ticker = ticker
        self.cache_dir = cache_dir
        
        # Create cache directory if it doesn't exist
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
            print(f"Created cache directory: {cache_dir}")
    
    def collect_alpha_vantage_news(
        self,
        api_key: str,
        start_date: str,
        end_date: str,
        topics: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Collect news from Alpha Vantage News & Sentiment API.
        
        Args:
            api_key: Alpha Vantage API key
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            topics: Optional list of topics (e.g., ['banking', 'financial_markets'])
        
        Returns:
            DataFrame with columns: date, title, summary, source, url, sentiment_score, sentiment_label
        """
        print(f"Collecting Alpha Vantage news for {self.ticker}...")
        
        # Check cache first
        cache_file = os.path.join(
            self.cache_dir, 
            f"alphavantage_{self.ticker}_{start_date}_{end_date}.csv"
        )
        
        if os.path.exists(cache_file):
            print(f"Loading from cache: {cache_file}")
            return pd.read_csv(cache_file, parse_dates=['date'])
        
        # Prepare API request
        base_url = "https://www.alphavantage.co/query"
        
        # Extract company symbol without exchange suffix for better search
        symbol = self.ticker.split('.')[0]  # 'ANZ' from 'ANZ.AX'
        
        params = {
            'function': 'NEWS_SENTIMENT',
            'tickers': symbol,
            'apikey': api_key,
            'limit': 1000,  # Maximum allowed
            'sort': 'LATEST'
        }
        
        # Add time range if supported
        params['time_from'] = start_date.replace('-', '') + 'T0000'
        params['time_to'] = end_date.replace('-', '') + 'T2359'
        
        # Add topics if provided
        if topics:
            params['topics'] = ','.join(topics)
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            # Check for API errors
            if 'Error Message' in data:
                raise Exception(f"API Error: {data['Error Message']}")
            
            if 'Note' in data:
                print(f"API Note: {data['Note']}")
                return pd.DataFrame()  # Return empty if rate limited
            
            # Parse the news feed
            news_items = []
            
            if 'feed' in data:
                for item in data['feed']:
                    # Parse timestamp
                    time_published = item.get('time_published', '')
                    date = self._parse_alphavantage_time(time_published)
                    
                    # Get ticker-specific sentiment if available
                    sentiment_score = None
                    sentiment_label = None
                    
                    if 'ticker_sentiment' in item:
                        for ticker_sent in item['ticker_sentiment']:
                            if ticker_sent.get('ticker') == symbol:
                                sentiment_score = float(ticker_sent.get('ticker_sentiment_score', 0))
                                sentiment_label = ticker_sent.get('ticker_sentiment_label', 'Neutral')
                                break
                    
                    # Use overall sentiment if ticker-specific not available
                    if sentiment_score is None and 'overall_sentiment_score' in item:
                        sentiment_score = float(item.get('overall_sentiment_score', 0))
                        sentiment_label = item.get('overall_sentiment_label', 'Neutral')
                    
                    news_items.append({
                        'date': date,
                        'title': item.get('title', ''),
                        'summary': item.get('summary', ''),
                        'source': item.get('source', ''),
                        'url': item.get('url', ''),
                        'sentiment_score': sentiment_score if sentiment_score is not None else 0.0,
                        'sentiment_label': sentiment_label if sentiment_label else 'Neutral',
                        'relevance_score': self._get_ticker_relevance(item, symbol)
                    })
            
            # Create DataFrame
            df = pd.DataFrame(news_items)
            
            if not df.empty:
                # Filter by date range
                df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
                
                # Sort by date
                df = df.sort_values('date').reset_index(drop=True)
                
                # Save to cache
                df.to_csv(cache_file, index=False)
                print(f"Collected {len(df)} news articles from Alpha Vantage")
            else:
                print("No news articles found")
            
            return df
            
        except Exception as e:
            print(f"Error collecting Alpha Vantage news: {e}")
            return pd.DataFrame()
    
    
    # Helper methods
    
    def _parse_alphavantage_time(self, time_str: str) -> str:
        """Parse Alpha Vantage timestamp format (YYYYMMDDTHHmmss) to YYYY-MM-DD."""
        if not time_str or len(time_str) < 8:
            return ''
        try:
            return f"{time_str[0:4]}-{time_str[4:6]}-{time_str[6:8]}"
        except:
            return ''
    
    def _get_ticker_relevance(self, item: Dict, symbol: str) -> float:
        """Extract relevance score for a specific ticker from news item."""
        if 'ticker_sentiment' in item:
            for ticker_sent in item['ticker_sentiment']:
                if ticker_sent.get('ticker') == symbol:
                    return float(ticker_sent.get('relevance_score', 0))
        return 0.0