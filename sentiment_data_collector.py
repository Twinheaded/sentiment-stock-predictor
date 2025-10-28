"""
Sentiment Data Collector Module

This module handles the collection of financial news data from various APIs
and preprocesses it for sentiment analysis.

Supported sources:
- Alpha Vantage News & Sentiment API
- Finnhub Market News API
- NewsAPI (general news with keyword filtering)
"""

import os
import json
import time
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import numpy as np


class SentimentDataCollector:
    """
    Collects financial news data from various APIs and preprocesses it.
    """
    
    def __init__(self, ticker: str, cache_dir: str = "sentiment_cache"):
        """
        Initialize the data collector.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'ANZ.AX')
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
    
    def collect_finnhub_news(
        self,
        api_key: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        Collect company news from Finnhub API.
        
        Args:
            api_key: Finnhub API key
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        
        Returns:
            DataFrame with columns: date, title, summary, source, url
        """
        print(f"Collecting Finnhub news for {self.ticker}...")
        
        # Check cache first
        cache_file = os.path.join(
            self.cache_dir,
            f"finnhub_{self.ticker}_{start_date}_{end_date}.csv"
        )

        if os.path.exists(cache_file):
            print(f"Loading from cache: {cache_file}")
            return pd.read_csv(cache_file, parse_dates=['date'])
        
        base_url = "https://finnhub.io/api/v1/company-news"
        
        # Convert dates to Unix timestamps
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        # Finnhub might not support .AX suffix, try without
        symbol = self.ticker.replace('.AX', '')
        
        params = {
            'symbol': symbol,
            'from': start_date,
            'to': end_date,
            'token': api_key
        }
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            news_items = []
            for item in data:
                # Convert Unix timestamp to date
                date = datetime.fromtimestamp(item['datetime']).strftime('%Y-%m-%d')
                
                news_items.append({
                    'date': date,
                    'title': item.get('headline', ''),
                    'summary': item.get('summary', ''),
                    'source': item.get('source', ''),
                    'url': item.get('url', ''),
                    'category': item.get('category', ''),
                    'image': item.get('image', '')
                })
            
            df = pd.DataFrame(news_items)
            
            if not df.empty:
                df = df.sort_values('date').reset_index(drop=True)
                df.to_csv(cache_file, index=False)
                print(f"Collected {len(df)} news articles from Finnhub")
            else:
                print("No news articles found")
            
            return df
            
        except Exception as e:
            print(f"Error collecting Finnhub news: {e}")
            return pd.DataFrame()
    
    def collect_newsapi_articles(
        self,
        api_key: str,
        start_date: str,
        end_date: str,
        keywords: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Collect news from NewsAPI with keyword filtering.
        
        Args:
            api_key: NewsAPI key
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            keywords: Keywords to search for (e.g., ['ANZ', 'Australia bank'])
        
        Returns:
            DataFrame with columns: date, title, summary, source, url
        """
        print(f"Collecting NewsAPI articles for {self.ticker}...")
        
        # Check cache first
        cache_file = os.path.join(
            self.cache_dir,
            f"newsapi_{self.ticker}_{start_date}_{end_date}.csv"
        )
        
        if os.path.exists(cache_file):
            print(f"Loading from cache: {cache_file}")
            return pd.read_csv(cache_file, parse_dates=['date'])
        
        base_url = "https://newsapi.org/v2/everything"
        
        # Default keywords if not provided
        if keywords is None:
            symbol = self.ticker.split('.')[0]
            keywords = [f"{symbol} stock", f"{symbol} bank"]
        
        # Build query string
        query = ' OR '.join(keywords)
        
        params = {
            'q': query,
            'from': start_date,
            'to': end_date,
            'language': 'en',
            'sortBy': 'publishedAt',
            'apiKey': api_key,
            'pageSize': 100  # Maximum per request
        }
        
        all_articles = []
        
        try:
            # NewsAPI paginates results
            page = 1
            while True:
                params['page'] = page
                response = requests.get(base_url, params=params)
                response.raise_for_status()
                data = response.json()
                
                if data['status'] != 'ok':
                    break
                
                articles = data.get('articles', [])
                if not articles:
                    break
                
                for article in articles:
                    # Parse published date
                    published_at = article.get('publishedAt', '')
                    date = published_at.split('T')[0] if published_at else ''
                    
                    all_articles.append({
                        'date': date,
                        'title': article.get('title', ''),
                        'summary': article.get('description', ''),
                        'source': article.get('source', {}).get('name', ''),
                        'url': article.get('url', ''),
                        'content': article.get('content', '')
                    })
                
                # Check if there are more pages
                total_results = data.get('totalResults', 0)
                if page * 100 >= total_results:
                    break
                
                page += 1
                time.sleep(0.5)  # Rate limiting
            
            df = pd.DataFrame(all_articles)
            
            if not df.empty:
                df = df.sort_values('date').reset_index(drop=True)
                df.to_csv(cache_file, index=False)
                print(f"Collected {len(df)} articles from NewsAPI")
            else:
                print("No articles found")
            
            return df
            
        except Exception as e:
            print(f"Error collecting NewsAPI articles: {e}")
            return pd.DataFrame()
    
    def aggregate_daily_sentiment(
        self,
        news_df: pd.DataFrame,
        sentiment_column: str = 'sentiment_score'
    ) -> pd.DataFrame:
        """
        Aggregate news sentiment scores to daily level.
        
        Args:
            news_df: DataFrame with news data including sentiment scores
            sentiment_column: Name of the sentiment score column
        
        Returns:
            DataFrame with daily aggregated sentiment features
        """
        if news_df.empty:
            return pd.DataFrame()
        
        print("Aggregating sentiment to daily level...")
        
        # Ensure date column is datetime
        news_df['date'] = pd.to_datetime(news_df['date'])
        
        # Group by date and aggregate
        daily_sentiment = news_df.groupby('date').agg({
            sentiment_column: ['mean', 'std', 'min', 'max', 'count']
        }).reset_index()
        
        # Flatten column names
        daily_sentiment.columns = [
            'date',
            'sentiment_mean',
            'sentiment_std',
            'sentiment_min',
            'sentiment_max',
            'news_volume'
        ]
        
        # Fill NaN std with 0 (happens when only 1 article per day)
        daily_sentiment['sentiment_std'].fillna(0, inplace=True)
        
        # Add rolling features (3-day and 7-day moving averages)
        daily_sentiment = daily_sentiment.sort_values('date')
        daily_sentiment['sentiment_ma3'] = daily_sentiment['sentiment_mean'].rolling(window=3, min_periods=1).mean()
        daily_sentiment['sentiment_ma7'] = daily_sentiment['sentiment_mean'].rolling(window=7, min_periods=1).mean()
        
        print(f"Aggregated {len(daily_sentiment)} days of sentiment data")
        
        return daily_sentiment
    
    def merge_with_stock_data(
        self,
        stock_df: pd.DataFrame,
        sentiment_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Merge sentiment data with stock price data, aligned by date.
        
        Args:
            stock_df: DataFrame with stock price data (must have date index)
            sentiment_df: DataFrame with daily sentiment data
        
        Returns:
            DataFrame with merged stock and sentiment data
        """
        print("Merging sentiment data with stock data...")
        
        # Ensure stock_df has date as a column (not just index)
        if 'Date' not in stock_df.columns and stock_df.index.name == 'Date':
            stock_df = stock_df.reset_index()
        
        # Ensure date columns are datetime
        stock_df['Date'] = pd.to_datetime(stock_df['Date'])
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
        
        # Merge on date
        merged_df = pd.merge(
            stock_df,
            sentiment_df,
            left_on='Date',
            right_on='date',
            how='left'  # Keep all stock trading days
        )
        
        # Drop duplicate date column
        if 'date' in merged_df.columns:
            merged_df = merged_df.drop('date', axis=1)
        
        # Fill missing sentiment values with 0 (neutral) or forward fill
        sentiment_columns = [
            'sentiment_mean', 'sentiment_std', 'sentiment_min', 
            'sentiment_max', 'news_volume', 'sentiment_ma3', 'sentiment_ma7'
        ]
        
        for col in sentiment_columns:
            if col in merged_df.columns:
                # Forward fill for a few days (weekend/holidays)
                merged_df[col].fillna(method='ffill', limit=3, inplace=True)
                # Then fill remaining with neutral/zero
                if col == 'news_volume':
                    merged_df[col].fillna(0, inplace=True)
                else:
                    merged_df[col].fillna(0, inplace=True)
        
        print(f"Merged dataset has {len(merged_df)} rows with sentiment features")
        
        return merged_df
    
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