"""
Quick Start Script for Sentiment Data Collection

This script helps you quickly collect financial news and sentiment data
for your stock prediction project.

Usage:
    python quick_start_sentiment_collection.py

Before running:
    1. Create api_keys.py from api_keys_template.py
    2. Add your Alpha Vantage API key
    3. Run this script

The script will:
    - Collect news articles for your ticker
    - Generate sentiment scores
    - Aggregate to daily level
    - Save cached data for future use
"""

from sentiment_data_collector import SentimentDataCollector
import pandas as pd
import os

# Try to import API keys
try:
    from api_keys import ALPHA_VANTAGE_API_KEY
    
    if ALPHA_VANTAGE_API_KEY == "PASTE_YOUR_ALPHA_VANTAGE_KEY_HERE":
        print("=" * 70)
        print("ERROR: API key not configured!")
        print("=" * 70)
        print("\nPlease follow these steps:")
        print("1. Copy 'api_keys_template.py' to 'api_keys.py'")
        print("2. Edit api_keys.py and add your Alpha Vantage API key")
        print("3. Get a free key at: https://www.alphavantage.co/support/#api-key")
        print("4. Run this script again")
        print("\nFor detailed instructions, see: SENTIMENT_SETUP_GUIDE.md")
        print("=" * 70)
        exit(1)
        
except ImportError:
    print("=" * 70)
    print("ERROR: api_keys.py not found!")
    print("=" * 70)
    print("\nPlease follow these steps:")
    print("1. Copy 'api_keys_template.py' to 'api_keys.py'")
    print("   Command: cp api_keys_template.py api_keys.py")
    print("2. Edit api_keys.py and add your Alpha Vantage API key")
    print("3. Run this script again")
    print("\nFor detailed instructions, see: SENTIMENT_SETUP_GUIDE.md")
    print("=" * 70)
    exit(1)

# Configuration
TICKER = "IBM"
START_DATE = "2020-01-01"
END_DATE = "2023-12-31"

print("=" * 70)
print("SENTIMENT DATA COLLECTION - QUICK START")
print("=" * 70)
print(f"\nConfiguration:")
print(f"  Ticker: {TICKER}")
print(f"  Date Range: {START_DATE} to {END_DATE}")
print(f"  Data Source: Alpha Vantage")
print("\n" + "=" * 70)

# Initialize collector
collector = SentimentDataCollector(TICKER)

# Step 1: Collect news data
print("\n[Step 1/4] Collecting news articles...")
print("This may take a minute depending on API response time...")

try:
    news_df = collector.collect_alpha_vantage_news(
        api_key=ALPHA_VANTAGE_API_KEY,
        start_date=START_DATE,
        end_date=END_DATE
    )
    
    if news_df.empty:
        print("\n⚠️  WARNING: No articles collected!")
        print("\nPossible reasons:")
        print("1. API key may be invalid or expired")
        print("2. API rate limit exceeded (25 calls/day for free tier)")
        print("3. No news articles found for this ticker/date range")
        print("4. Ticker symbol format issue (try 'ANZ' instead of 'ANZ.AX')")
        print("\nTroubleshooting:")
        print("- Verify your API key at https://www.alphavantage.co/")
        print("- Try a different date range")
        print("- Check if data is already cached in sentiment_cache/")
        exit(1)
    
    print(f"✓ Successfully collected {len(news_df)} articles")
    
    # Display sample
    print("\n[Step 2/4] Sample of collected data:")
    print("-" * 70)
    print(news_df[['date', 'title', 'sentiment_score', 'sentiment_label']].head())
    print("-" * 70)
    
except Exception as e:
    print(f"\n✗ Error collecting data: {e}")
    print("\nPlease check:")
    print("1. Your internet connection")
    print("2. Your API key is valid")
    print("3. You haven't exceeded the rate limit")
    exit(1)

# Step 2: Aggregate to daily sentiment
print("\n[Step 3/4] Aggregating sentiment to daily level...")

try:
    daily_sentiment = collector.aggregate_daily_sentiment(news_df)
    
    print(f"✓ Created daily sentiment data for {len(daily_sentiment)} days")
    
    # Display summary statistics
    print("\n[Step 4/4] Sentiment Summary Statistics:")
    print("-" * 70)
    print(daily_sentiment[['sentiment_mean', 'sentiment_std', 'news_volume']].describe())
    print("-" * 70)
    
    # Display sentiment distribution
    print("\nSentiment Label Distribution:")
    if 'sentiment_label' in news_df.columns:
        print(news_df['sentiment_label'].value_counts())
    
except Exception as e:
    print(f"\n✗ Error aggregating sentiment: {e}")
    exit(1)

# Step 3: Save processed data
output_file = f"sentiment_cache/daily_sentiment_{TICKER}_{START_DATE}_{END_DATE}.csv"
try:
    daily_sentiment.to_csv(output_file, index=False)
    print(f"\n✓ Saved daily sentiment data to: {output_file}")
except Exception as e:
    print(f"\n⚠️  Warning: Could not save to file: {e}")

# Step 4: Data quality check
print("\n" + "=" * 70)
print("DATA QUALITY REPORT")
print("=" * 70)

# Check coverage
date_range = pd.date_range(start=START_DATE, end=END_DATE, freq='D')
trading_days = len(date_range) - len(date_range[date_range.weekday >= 5])  # Approximate
coverage = (len(daily_sentiment) / trading_days) * 100 if trading_days > 0 else 0

print(f"\nDate Coverage:")
print(f"  Total days in range: {len(date_range)}")
print(f"  Estimated trading days: {trading_days}")
print(f"  Days with sentiment data: {len(daily_sentiment)}")
print(f"  Coverage: {coverage:.1f}%")

print(f"\nNews Article Statistics:")
print(f"  Total articles: {len(news_df)}")
print(f"  Average articles per day: {len(news_df) / len(daily_sentiment):.2f}")
print(f"  Days with >5 articles: {(daily_sentiment['news_volume'] > 5).sum()}")
print(f"  Days with 0 articles: {(daily_sentiment['news_volume'] == 0).sum()}")

print(f"\nSentiment Statistics:")
print(f"  Average sentiment: {daily_sentiment['sentiment_mean'].mean():.4f}")
print(f"  Sentiment std dev: {daily_sentiment['sentiment_mean'].std():.4f}")
print(f"  Most positive day: {daily_sentiment['sentiment_mean'].max():.4f}")
print(f"  Most negative day: {daily_sentiment['sentiment_mean'].min():.4f}")

# Check for data quality issues
print("\nData Quality Checks:")
issues_found = False

if coverage < 50:
    print("  ⚠️  Low date coverage (<50%) - Consider collecting more data")
    issues_found = True
else:
    print("  ✓ Good date coverage")

if (daily_sentiment['news_volume'] == 0).sum() > len(daily_sentiment) * 0.3:
    print("  ⚠️  Many days with no articles (>30%) - This is normal for less-covered stocks")
    issues_found = True
else:
    print("  ✓ Acceptable news volume")

if daily_sentiment['sentiment_mean'].std() < 0.05:
    print("  ⚠️  Low sentiment variance - May not be useful for prediction")
    issues_found = True
else:
    print("  ✓ Good sentiment variance")

if not issues_found:
    print("\n✓ No major data quality issues detected!")

# Next steps
print("\n" + "=" * 70)
print("SUCCESS! Data collection complete.")
print("=" * 70)
print("\nNext Steps:")
print("1. Review the saved CSV file in sentiment_cache/")
print("2. If coverage is low, consider:")
print("   - Collecting data for additional years (2020-2022)")
print("   - Using multiple API sources (Finnhub, NewsAPI)")
print("   - Trying different ticker formats ('ANZ' vs 'ANZ.AX')")
print("3. Proceed to sentiment analysis and feature engineering")
print("4. Run: python sentiment_feature_engineering.py (coming next)")
print("\nFor more options, see: SENTIMENT_SETUP_GUIDE.md")
print("=" * 70)

# Save a quick reference of what was collected
summary_file = "sentiment_cache/collection_summary.txt"
with open(summary_file, 'w') as f:
    f.write(f"Sentiment Data Collection Summary\n")
    f.write(f"=" * 50 + "\n\n")
    f.write(f"Collection Date: {pd.Timestamp.now()}\n")
    f.write(f"Ticker: {TICKER}\n")
    f.write(f"Date Range: {START_DATE} to {END_DATE}\n")
    f.write(f"Total Articles: {len(news_df)}\n")
    f.write(f"Days with Data: {len(daily_sentiment)}\n")
    f.write(f"Average Sentiment: {daily_sentiment['sentiment_mean'].mean():.4f}\n")
    f.write(f"\nOutput File: {output_file}\n")

print(f"\n✓ Summary saved to: {summary_file}")