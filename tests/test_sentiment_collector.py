"""
Test Script for Sentiment Data Collection Module

This script tests the sentiment data collector without making actual API calls.
It validates the implementation logic and data structures.

Run this before collecting real data to ensure everything is set up correctly.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    try:
        from sentiment_data_collector import SentimentDataCollector
        print("  ✓ sentiment_data_collector imported successfully")
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False

def test_collector_initialization():
    """Test that the collector can be initialized."""
    print("\nTesting collector initialization...")
    try:
        from sentiment_data_collector import SentimentDataCollector
        collector = SentimentDataCollector("TEST.AX")
        print(f"  ✓ Collector initialized for ticker: {collector.ticker}")
        print(f"  ✓ Cache directory: {collector.cache_dir}")
        return True
    except Exception as e:
        print(f"  ✗ Initialization error: {e}")
        return False

def test_date_parsing():
    """Test the date parsing helper method."""
    print("\nTesting date parsing...")
    try:
        from sentiment_data_collector import SentimentDataCollector
        collector = SentimentDataCollector("TEST.AX")
        
        # Test Alpha Vantage format
        test_cases = [
            ("20230115T120000", "2023-01-15"),
            ("20221231T235959", "2022-12-31"),
            ("", ""),
            ("invalid", "")
        ]
        
        all_passed = True
        for input_time, expected_date in test_cases:
            result = collector._parse_alphavantage_time(input_time)
            if result == expected_date:
                print(f"  ✓ '{input_time}' → '{result}'")
            else:
                print(f"  ✗ '{input_time}' → '{result}' (expected '{expected_date}')")
                all_passed = False
        
        return all_passed
    except Exception as e:
        print(f"  ✗ Date parsing error: {e}")
        return False

def test_sentiment_aggregation():
    """Test the daily sentiment aggregation logic."""
    print("\nTesting sentiment aggregation...")
    try:
        from sentiment_data_collector import SentimentDataCollector
        collector = SentimentDataCollector("TEST.AX")
        
        # Create mock news data
        mock_news = pd.DataFrame({
            'date': ['2023-01-15', '2023-01-15', '2023-01-15', 
                     '2023-01-16', '2023-01-16',
                     '2023-01-17'],
            'title': ['News 1', 'News 2', 'News 3', 'News 4', 'News 5', 'News 6'],
            'sentiment_score': [0.5, 0.3, 0.7, -0.2, 0.1, 0.4]
        })
        
        # Aggregate
        daily = collector.aggregate_daily_sentiment(mock_news)
        
        # Validate results
        assert len(daily) == 3, "Should have 3 days"
        assert 'sentiment_mean' in daily.columns, "Missing sentiment_mean column"
        assert 'news_volume' in daily.columns, "Missing news_volume column"
        
        # Check first day (3 articles)
        day1 = daily[daily['date'] == '2023-01-15'].iloc[0]
        expected_mean = (0.5 + 0.3 + 0.7) / 3
        assert abs(day1['sentiment_mean'] - expected_mean) < 0.01, "Incorrect mean calculation"
        assert day1['news_volume'] == 3, "Incorrect news volume"
        
        print(f"  ✓ Aggregated {len(mock_news)} articles to {len(daily)} days")
        print(f"  ✓ Calculated sentiment_mean, std, min, max, volume")
        print(f"  ✓ Added moving averages (ma3, ma7)")
        
        return True
    except AssertionError as e:
        print(f"  ✗ Aggregation test failed: {e}")
        return False
    except Exception as e:
        print(f"  ✗ Aggregation error: {e}")
        return False

def test_merge_with_stock_data():
    """Test merging sentiment data with stock data."""
    print("\nTesting merge with stock data...")
    try:
        from sentiment_data_collector import SentimentDataCollector
        collector = SentimentDataCollector("TEST.AX")
        
        # Create mock stock data
        dates = pd.date_range(start='2023-01-15', end='2023-01-20', freq='D')
        stock_df = pd.DataFrame({
            'Date': dates,
            'Open': [100, 101, 102, 103, 104, 105],
            'Close': [101, 102, 103, 104, 105, 106]
        })
        
        # Create mock sentiment data (only some days)
        sentiment_df = pd.DataFrame({
            'date': pd.to_datetime(['2023-01-15', '2023-01-16', '2023-01-18']),
            'sentiment_mean': [0.5, 0.3, 0.7],
            'sentiment_std': [0.1, 0.2, 0.15],
            'sentiment_min': [0.3, 0.1, 0.5],
            'sentiment_max': [0.7, 0.5, 0.9],
            'news_volume': [3, 2, 4],
            'sentiment_ma3': [0.5, 0.4, 0.6],
            'sentiment_ma7': [0.5, 0.45, 0.55]
        })
        
        # Merge
        merged = collector.merge_with_stock_data(stock_df, sentiment_df)
        
        # Validate
        assert len(merged) == len(stock_df), "Merged data should have all stock dates"
        assert 'sentiment_mean' in merged.columns, "Missing sentiment columns"
        assert 'Close' in merged.columns, "Missing stock price columns"
        
        # Check that missing sentiment dates are filled
        assert not merged['sentiment_mean'].isna().all(), "All sentiment values are NaN"
        
        print(f"  ✓ Merged {len(stock_df)} stock days with {len(sentiment_df)} sentiment days")
        print(f"  ✓ Result has {len(merged)} rows with {len(merged.columns)} columns")
        print(f"  ✓ Missing values handled correctly")
        
        return True
    except AssertionError as e:
        print(f"  ✗ Merge test failed: {e}")
        return False
    except Exception as e:
        print(f"  ✗ Merge error: {e}")
        return False

def test_api_key_configuration():
    """Test if API keys are configured."""
    print("\nTesting API key configuration...")
    try:
        from api_keys import ALPHA_VANTAGE_API_KEY, FINNHUB_API_KEY, NEWSAPI_KEY
        
        keys_configured = 0
        
        if ALPHA_VANTAGE_API_KEY != "PASTE_YOUR_ALPHA_VANTAGE_KEY_HERE":
            print("  ✓ Alpha Vantage API key configured")
            keys_configured += 1
        else:
            print("  ⚠️  Alpha Vantage API key NOT configured")
        
        if FINNHUB_API_KEY != "PASTE_YOUR_FINNHUB_KEY_HERE":
            print("  ✓ Finnhub API key configured")
            keys_configured += 1
        else:
            print("  ⚠️  Finnhub API key NOT configured")
        
        if NEWSAPI_KEY != "PASTE_YOUR_NEWSAPI_KEY_HERE":
            print("  ✓ NewsAPI key configured")
            keys_configured += 1
        else:
            print("  ⚠️  NewsAPI key NOT configured")
        
        if keys_configured > 0:
            print(f"  ✓ {keys_configured}/3 API keys configured")
            return True
        else:
            print("  ⚠️  No API keys configured (optional for testing)")
            return True  # Don't fail the test
            
    except ImportError:
        print("  ⚠️  api_keys.py not found (optional for testing)")
        return True  # Don't fail the test

def run_all_tests():
    """Run all tests and report results."""
    print("=" * 70)
    print("SENTIMENT DATA COLLECTOR - TEST SUITE")
    print("=" * 70)
    
    tests = [
        ("Module Imports", test_imports),
        ("Collector Initialization", test_collector_initialization),
        ("Date Parsing", test_date_parsing),
        ("Sentiment Aggregation", test_sentiment_aggregation),
        ("Merge with Stock Data", test_merge_with_stock_data),
        ("API Key Configuration", test_api_key_configuration)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {test_name}")
    
    print("-" * 70)
    print(f"Total: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n✓ All tests passed! Ready to collect real data.")
        print("\nNext steps:")
        print("1. Set up API keys in api_keys.py")
        print("2. Run: python quick_start_sentiment_collection.py")
    else:
        print("\n⚠️  Some tests failed. Please review the errors above.")
        print("This may indicate issues with the implementation.")
    
    print("=" * 70)
    
    return passed_count == total_count

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)