"""
Task 2: Sentiment Analysis Integration Script

This script:
1. Loads collected news data from Task 1
2. Applies multiple sentiment analysis tools
3. Compares tool performance
4. Validates against price movements
5. Generates enhanced sentiment features

Usage:
    python run_sentiment_analysis.py
"""

import pandas as pd
import os
import sys
from sentiment_analyzer import SentimentAnalyzer, validate_sentiment_with_price_movement

# Configuration
TICKER = "IBM"
START_DATE = "2020-01-01"
END_DATE = "2023-12-31"

# File paths
SENTIMENT_CACHE_DIR = "sentiment_cache"
NEWS_FILE = f"{SENTIMENT_CACHE_DIR}/alphavantage_{TICKER}_{START_DATE}_{END_DATE}.csv"
STOCK_DATA_FILE = f"data_cache/{TICKER}_{START_DATE}_{END_DATE}.csv"

print("="*70)
print("TASK 2: SENTIMENT ANALYSIS")
print("="*70)
print(f"\nConfiguration:")
print(f"  Ticker: {TICKER}")
print(f"  Date Range: {START_DATE} to {END_DATE}")
print(f"  News Data: {NEWS_FILE}")
print(f"  Stock Data: {STOCK_DATA_FILE}")
print("\n" + "="*70)

# Step 1: Load collected news data
print("\n[Step 1/6] Loading collected news data...")

if not os.path.exists(NEWS_FILE):
    print(f"✗ Error: News data not found at {NEWS_FILE}")
    print("\nPlease run Task 1 first:")
    print("  python quick_start_sentiment_collection.py")
    sys.exit(1)

try:
    news_df = pd.read_csv(NEWS_FILE, parse_dates=['date'])
    print(f"✓ Loaded {len(news_df)} news articles")
    print(f"  Date range: {news_df['date'].min()} to {news_df['date'].max()}")
    
    # Display sample
    print("\nSample of loaded data:")
    print(news_df[['date', 'title', 'sentiment_score', 'sentiment_label']].head(3))
    
except Exception as e:
    print(f"✗ Error loading news data: {e}")
    sys.exit(1)

# Step 2: Initialize sentiment analyzer
print("\n[Step 2/6] Initializing sentiment analysis tools...")

# Set enable_finbert=True if you want to use FinBERT (slower but more accurate)
# For faster testing, set to False
USE_FINBERT = False  # Change to True for FinBERT analysis

try:
    analyzer = SentimentAnalyzer(enable_finbert=USE_FINBERT)
    
    tools_available = [tool for tool, available in analyzer.tools_loaded.items() if available]
    if not tools_available:
        print("✗ No sentiment tools available!")
        print("Please install: pip install vaderSentiment textblob")
        sys.exit(1)
    
    print(f"✓ Using tools: {', '.join(tools_available)}")
    
except Exception as e:
    print(f"✗ Error initializing analyzer: {e}")
    sys.exit(1)

# Step 3: Analyze sentiment with multiple tools
print("\n[Step 3/6] Analyzing sentiment with multiple tools...")
print("This may take a few minutes depending on the number of articles...")

try:
    # Analyze all articles
    news_with_sentiment = analyzer.analyze_dataframe(
        news_df,
        text_column='title',
        summary_column='summary',
        tools=tools_available
    )
    
    print("\n✓ Sentiment analysis complete!")
    
    # Display sample results
    print("\nSample sentiment scores:")
    display_cols = ['date', 'title']
    if 'sentiment_score' in news_with_sentiment.columns:
        display_cols.append('sentiment_score')
    if 'vader_compound' in news_with_sentiment.columns:
        display_cols.append('vader_compound')
    if 'textblob_polarity' in news_with_sentiment.columns:
        display_cols.append('textblob_polarity')
    if 'finbert_score' in news_with_sentiment.columns:
        display_cols.append('finbert_score')
    
    print(news_with_sentiment[display_cols].head())
    
    # Save enhanced news data
    enhanced_file = f"{SENTIMENT_CACHE_DIR}/news_multi_sentiment_{TICKER}_{START_DATE}_{END_DATE}.csv"
    news_with_sentiment.to_csv(enhanced_file, index=False)
    print(f"\n✓ Saved enhanced news data to: {enhanced_file}")
    
except Exception as e:
    print(f"✗ Error during sentiment analysis: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: Compare sentiment tools
print("\n[Step 4/6] Comparing sentiment analysis tools...")

try:
    correlation_matrix = analyzer.compare_tools(
        news_with_sentiment,
        alphavantage_column='sentiment_score'
    )
    
    # Save correlation matrix
    if not correlation_matrix.empty:
        corr_file = f"{SENTIMENT_CACHE_DIR}/sentiment_tool_correlation_{TICKER}.csv"
        correlation_matrix.to_csv(corr_file)
        print(f"\n✓ Saved correlation matrix to: {corr_file}")
    
except Exception as e:
    print(f"⚠️  Warning: Could not compare tools: {e}")

# Step 5: Aggregate to daily level
print("\n[Step 5/6] Aggregating multi-tool sentiment to daily level...")

try:
    daily_sentiment = analyzer.aggregate_multi_tool_sentiment(news_with_sentiment)
    
    print("\nDaily sentiment summary:")
    print(daily_sentiment.head())
    
    # Save daily aggregated data
    daily_file = f"{SENTIMENT_CACHE_DIR}/daily_multi_sentiment_{TICKER}_{START_DATE}_{END_DATE}.csv"
    daily_sentiment.to_csv(daily_file, index=False)
    print(f"\n✓ Saved daily multi-tool sentiment to: {daily_file}")
    
except Exception as e:
    print(f"✗ Error aggregating sentiment: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 6: Validate against price movements
print("\n[Step 6/6] Validating sentiment against price movements...")

if os.path.exists(STOCK_DATA_FILE):
    try:
        stock_df = pd.read_csv(STOCK_DATA_FILE, parse_dates=['Date'])
        print(f"✓ Loaded stock data ({len(stock_df)} days)")
        
        # Validate different sentiment scores
        validation_results = {}
        
        # Test each available sentiment column
        test_columns = []
        if 'sentiment_score_mean' in daily_sentiment.columns:
            test_columns.append(('Alpha Vantage', 'sentiment_score_mean'))
        if 'vader_compound_mean' in daily_sentiment.columns:
            test_columns.append(('VADER', 'vader_compound_mean'))
        if 'textblob_polarity_mean' in daily_sentiment.columns:
            test_columns.append(('TextBlob', 'textblob_polarity_mean'))
        if 'finbert_score_mean' in daily_sentiment.columns:
            test_columns.append(('FinBERT', 'finbert_score_mean'))
        if 'ensemble_sentiment' in daily_sentiment.columns:
            test_columns.append(('Ensemble', 'ensemble_sentiment'))
        
        print("\nValidation Results:")
        print("-"*70)
        
        for name, column in test_columns:
            result = validate_sentiment_with_price_movement(
                daily_sentiment,
                stock_df,
                sentiment_column=column,
                lag_days=1
            )
            validation_results[name] = result
        
        # Save validation results
        validation_df = pd.DataFrame(validation_results).T
        validation_file = f"{SENTIMENT_CACHE_DIR}/sentiment_validation_{TICKER}.csv"
        validation_df.to_csv(validation_file)
        print(f"\n✓ Saved validation results to: {validation_file}")
        
        # Determine best tool
        if validation_results:
            best_tool = max(validation_results.items(), 
                           key=lambda x: x[1].get('correlation', 0))
            print(f"\n🏆 Best performing tool: {best_tool[0]}")
            print(f"   Correlation: {best_tool[1]['correlation']:.4f}")
            print(f"   Directional Accuracy: {best_tool[1]['directional_accuracy']*100:.2f}%")
        
    except Exception as e:
        print(f"⚠️  Could not validate against prices: {e}")
else:
    print(f"⚠️  Stock data not found at {STOCK_DATA_FILE}")
    print("   Skipping price validation")

# Final Summary
print("\n" + "="*70)
print("TASK 2 COMPLETE: SENTIMENT ANALYSIS")
print("="*70)

print("\n📊 Generated Files:")
print(f"  1. Enhanced news data: {enhanced_file}")
print(f"  2. Daily multi-sentiment: {daily_file}")
if not correlation_matrix.empty:
    print(f"  3. Tool correlation: {corr_file}")
if os.path.exists(STOCK_DATA_FILE):
    print(f"  4. Validation results: {validation_file}")

print("\n📈 Key Findings:")
print(f"  • Analyzed {len(news_with_sentiment)} articles")
print(f"  • Generated {len(daily_sentiment)} days of sentiment data")
print(f"  • Used {len(tools_available)} sentiment analysis tools")
if validation_results:
    avg_corr = sum(r.get('correlation', 0) for r in validation_results.values()) / len(validation_results)
    print(f"  • Average correlation with price: {avg_corr:.4f}")

print("\n✅ Next Steps:")
print("  1. Review the correlation matrix to see tool agreement")
print("  2. Check validation results to identify best tool")
print("  3. Proceed to Task 3: Feature Engineering")
print("  4. Run: python sentiment_feature_engineering.py (coming next)")

print("\n" + "="*70)

# Save summary
summary_file = f"{SENTIMENT_CACHE_DIR}/task2_summary.txt"
with open(summary_file, 'w') as f:
    f.write("Task 2: Sentiment Analysis - Summary\n")
    f.write("="*50 + "\n\n")
    f.write(f"Date: {pd.Timestamp.now()}\n")
    f.write(f"Ticker: {TICKER}\n")
    f.write(f"Articles Analyzed: {len(news_with_sentiment)}\n")
    f.write(f"Tools Used: {', '.join(tools_available)}\n\n")
    
    f.write("Validation Results:\n")
    f.write("-"*50 + "\n")
    for name, result in validation_results.items():
        f.write(f"{name}:\n")
        f.write(f"  Correlation: {result.get('correlation', 0):.4f}\n")
        f.write(f"  Directional Accuracy: {result.get('directional_accuracy', 0)*100:.2f}%\n")
        f.write(f"  Sample Size: {result.get('sample_size', 0)}\n\n")

print(f"✓ Summary saved to: {summary_file}")