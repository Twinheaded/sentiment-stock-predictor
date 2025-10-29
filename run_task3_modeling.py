"""
Task 3: Feature Engineering & Modeling - Main Script

This script:
1. Loads stock and sentiment data
2. Engineers features (technical + sentiment)
3. Creates binary classification target
4. Trains multiple models (baseline and enhanced)
5. Evaluates and compares performance
6. Shows sentiment adds value!

Usage:
    python run_task3_modeling.py
"""

import pandas as pd
import numpy as np
import os
import sys
from feature_engineering import StockFeatureEngineer, load_and_merge_data
from classification_models import StockClassifier, compare_models, create_baseline_model
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
TICKER = "IBM"
START_DATE = "2020-01-01"
END_DATE = "2023-12-31"

# File paths
STOCK_DATA_FILE = f"data_cache/{TICKER}_{START_DATE}_{END_DATE}.csv"
SENTIMENT_DATA_FILE = f"sentiment_cache/daily_multi_sentiment_{TICKER}_{START_DATE}_{END_DATE}.csv"
OUTPUT_DIR = "model_results"

# Create output directory
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print("="*70)
print("TASK 3: FEATURE ENGINEERING & MODELING")
print("="*70)
print(f"\nConfiguration:")
print(f"  Ticker: {TICKER}")
print(f"  Date Range: {START_DATE} to {END_DATE}")
print(f"  Stock Data: {STOCK_DATA_FILE}")
print(f"  Sentiment Data: {SENTIMENT_DATA_FILE}")
print("\n" + "="*70)

# Step 1: Load and merge data
print("\n[Step 1/7] Loading and merging data...")

if not os.path.exists(STOCK_DATA_FILE):
    print(f"✗ Error: Stock data not found at {STOCK_DATA_FILE}")
    print("\nPlease ensure you have stock price data in data_cache/")
    sys.exit(1)

if not os.path.exists(SENTIMENT_DATA_FILE):
    print(f"✗ Error: Sentiment data not found at {SENTIMENT_DATA_FILE}")
    print("\nPlease run Task 2 first:")
    print("  python run_sentiment_analysis.py")
    sys.exit(1)

try:
    merged_df = load_and_merge_data(STOCK_DATA_FILE, SENTIMENT_DATA_FILE)
    print(f"\n✓ Data loaded: {len(merged_df)} days")
    print(f"  Columns: {len(merged_df.columns)}")
    
except Exception as e:
    print(f"✗ Error loading data: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 2: Feature Engineering
print("\n[Step 2/7] Feature engineering...")

try:
    engineer = StockFeatureEngineer(prediction_horizon=1)
    
    data = engineer.prepare_modeling_data(
        merged_df,
        test_size=0.2,
        validation_size=0.1,
        scale=True,
        random_state=42
    )
    
    print(f"\n✓ Feature engineering complete")
    print(f"  Total features: {len(data['feature_names'])}")
    print(f"  Train/Val/Test split: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}")
    
except Exception as e:
    print(f"✗ Error in feature engineering: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 3: Create Baseline Model (No Sentiment)
print("\n[Step 3/7] Training BASELINE model (without sentiment features)...")

# Create version without sentiment features
sentiment_features = [f for f in data['feature_names'] 
                     if any(s in f.lower() for s in ['sentiment', 'vader', 'textblob', 'finbert', 'news'])]

print(f"  Removing {len(sentiment_features)} sentiment features")

baseline_features = [f for f in data['feature_names'] if f not in sentiment_features]
baseline_indices = [i for i, f in enumerate(data['feature_names']) if f in baseline_features]

# Create baseline data
X_train_baseline = data['X_train'][:, baseline_indices]
X_val_baseline = data['X_val'][:, baseline_indices]
X_test_baseline = data['X_test'][:, baseline_indices]

print(f"  Baseline features: {len(baseline_features)}")

try:
    # Train baseline
    baseline_model = StockClassifier(model_type='random_forest', random_state=42)
    baseline_model.create_model(
        handle_imbalance=True,
        n_estimators=100,
        max_depth=10
    )
    baseline_model.train(
        X_train_baseline, data['y_train'],
        X_val_baseline, data['y_val']
    )
    
    print("\n✓ Baseline model trained")
    
    # Evaluate baseline
    baseline_metrics = baseline_model.evaluate(X_test_baseline, data['y_test'], set_name="Baseline Test")
    
    # Feature importance
    baseline_importance = baseline_model.get_feature_importance(baseline_features, top_n=15)
    
except Exception as e:
    print(f"✗ Error training baseline: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: Create Enhanced Model (With Sentiment)
print("\n[Step 4/7] Training ENHANCED model (with sentiment features)...")

try:
    # Train enhanced model
    enhanced_model = StockClassifier(model_type='random_forest', random_state=42)
    enhanced_model.create_model(
        handle_imbalance=True,
        n_estimators=100,
        max_depth=10
    )
    enhanced_model.train(
        data['X_train'], data['y_train'],
        data['X_val'], data['y_val']
    )
    
    print("\n✓ Enhanced model trained")
    
    # Evaluate enhanced
    enhanced_metrics = enhanced_model.evaluate(data['X_test'], data['y_test'], set_name="Enhanced Test")
    
    # Feature importance
    enhanced_importance = enhanced_model.get_feature_importance(data['feature_names'], top_n=15)
    
except Exception as e:
    print(f"✗ Error training enhanced model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 5: Compare Models
print("\n[Step 5/7] Comparing baseline vs enhanced models...")

comparison_df = pd.DataFrame({
    'Model': ['Baseline (No Sentiment)', 'Enhanced (With Sentiment)'],
    'Accuracy': [baseline_metrics['accuracy'], enhanced_metrics['accuracy']],
    'Precision': [baseline_metrics['precision'], enhanced_metrics['precision']],
    'Recall': [baseline_metrics['recall'], enhanced_metrics['recall']],
    'F1 Score': [baseline_metrics['f1'], enhanced_metrics['f1']],
    'ROC AUC': [baseline_metrics['auc'], enhanced_metrics['auc']]
})

print("\n" + "="*70)
print("MODEL COMPARISON: BASELINE VS ENHANCED")
print("="*70)
print(comparison_df.to_string(index=False))

# Calculate improvement
improvement = {
    'Accuracy': (enhanced_metrics['accuracy'] - baseline_metrics['accuracy']) / baseline_metrics['accuracy'] * 100,
    'F1 Score': (enhanced_metrics['f1'] - baseline_metrics['f1']) / baseline_metrics['f1'] * 100,
    'ROC AUC': (enhanced_metrics['auc'] - baseline_metrics['auc']) / baseline_metrics['auc'] * 100
}

print("\n" + "="*70)
print("IMPROVEMENT WITH SENTIMENT")
print("="*70)
print(f"Accuracy:  {improvement['Accuracy']:+.2f}%")
print(f"F1 Score:  {improvement['F1 Score']:+.2f}%")
print(f"ROC AUC:   {improvement['ROC AUC']:+.2f}%")

if enhanced_metrics['f1'] > baseline_metrics['f1']:
    print("\n✓ Sentiment features IMPROVE model performance!")
else:
    print("\n⚠️  Sentiment features did not improve performance significantly")
    print("   This may indicate: need more data, different features, or model tuning")

# Save comparison
comparison_file = f"{OUTPUT_DIR}/model_comparison_{TICKER}.csv"
comparison_df.to_csv(comparison_file, index=False)
print(f"\n✓ Saved comparison to: {comparison_file}")

# Step 6: Additional Model Types
print("\n[Step 6/7] Training additional models for comparison...")

additional_models = {}

try:
    # Logistic Regression
    print("\n  Training Logistic Regression...")
    lr_model = StockClassifier(model_type='logistic', random_state=42)
    lr_model.create_model(handle_imbalance=True)
    lr_model.train(data['X_train'], data['y_train'])
    lr_metrics = lr_model.evaluate(data['X_test'], data['y_test'], set_name="Logistic Regression")
    additional_models['Logistic Regression'] = lr_model
    
    # XGBoost (if available)
    try:
        print("\n  Training XGBoost...")
        xgb_model = StockClassifier(model_type='xgboost', random_state=42)
        xgb_model.create_model(
            handle_imbalance=True,
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1
        )
        xgb_model.train(
            data['X_train'], data['y_train'],
            data['X_val'], data['y_val']
        )
        xgb_metrics = xgb_model.evaluate(data['X_test'], data['y_test'], set_name="XGBoost")
        additional_models['XGBoost'] = xgb_model
    except:
        print("  ⚠️  XGBoost not available (pip install xgboost)")
    
    print("\n✓ Additional models trained")
    
except Exception as e:
    print(f"  ⚠️  Some additional models failed: {e}")

# Step 7: Generate Summary Report
print("\n[Step 7/7] Generating summary report...")

summary_file = f"{OUTPUT_DIR}/task3_summary_{TICKER}.txt"
with open(summary_file, 'w', encoding="utf-8") as f:
    f.write("Task 3: Feature Engineering & Modeling - Summary\n")
    f.write("="*70 + "\n\n")
    
    f.write(f"Date: {pd.Timestamp.now()}\n")
    f.write(f"Ticker: {TICKER}\n")
    f.write(f"Date Range: {START_DATE} to {END_DATE}\n\n")
    
    f.write("Data Summary:\n")
    f.write(f"  Total samples: {len(merged_df)}\n")
    f.write(f"  Features created: {len(data['feature_names'])}\n")
    f.write(f"  Sentiment features: {len(sentiment_features)}\n")
    f.write(f"  Train/Val/Test: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}\n\n")
    
    f.write("Model Performance:\n")
    f.write("-"*70 + "\n")
    f.write(comparison_df.to_string(index=False))
    f.write("\n\n")
    
    f.write("Improvement with Sentiment:\n")
    f.write(f"  Accuracy:  {improvement['Accuracy']:+.2f}%\n")
    f.write(f"  F1 Score:  {improvement['F1 Score']:+.2f}%\n")
    f.write(f"  ROC AUC:   {improvement['ROC AUC']:+.2f}%\n\n")
    
    f.write("Top 10 Most Important Features (Enhanced Model):\n")
    f.write("-"*70 + "\n")
    for idx, row in enhanced_importance.head(10).iterrows():
        f.write(f"  {row['feature']:30s}: {row['importance']:.4f}\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("Conclusion:\n")
    if enhanced_metrics['f1'] > baseline_metrics['f1']:
        f.write("✓ Sentiment features successfully improved model performance.\n")
        f.write(f"  F1 Score increased by {improvement['F1 Score']:.2f}%\n")
        f.write("  This validates the use of sentiment analysis for stock prediction.\n")
    else:
        f.write("⚠️  Sentiment features did not significantly improve performance.\n")
        f.write("  Possible reasons: insufficient data, need different features,\n")
        f.write("  or sentiment may not be predictive for this stock/timeframe.\n")

print(f"\n✓ Summary saved to: {summary_file}")

# Save feature importance
importance_file = f"{OUTPUT_DIR}/feature_importance_{TICKER}.csv"
enhanced_importance.to_csv(importance_file, index=False)
print(f"✓ Feature importance saved to: {importance_file}")

# Final Summary
print("\n" + "="*70)
print("TASK 3 COMPLETE: FEATURE ENGINEERING & MODELING")
print("="*70)

print("\n📊 Generated Files:")
print(f"  1. Model comparison: {comparison_file}")
print(f"  2. Summary report: {summary_file}")
print(f"  3. Feature importance: {importance_file}")

print("\n📈 Key Findings:")
print(f"  • Total features: {len(data['feature_names'])} ({len(sentiment_features)} sentiment)")
print(f"  • Baseline F1: {baseline_metrics['f1']:.4f}")
print(f"  • Enhanced F1: {enhanced_metrics['f1']:.4f}")
print(f"  • Improvement: {improvement['F1 Score']:+.2f}%")

if enhanced_metrics['f1'] > baseline_metrics['f1']:
    print(f"\n✅ SUCCESS: Sentiment features improve prediction by {improvement['F1 Score']:.1f}%!")
else:
    print("\n⚠️  Sentiment did not improve performance significantly")
    print("   Consider: more data, feature selection, or model tuning")

print("\n✅ Next Steps:")
print("  1. Review feature importance to see which sentiment features help most")
print("  2. Proceed to Task 4: More detailed evaluation with confusion matrices")
print("  3. Tune hyperparameters if needed")
print("  4. Consider Task 5: Advanced enhancements (FinBERT fine-tuning, etc.)")

print("\n" + "="*70)

print("\n💡 For Your Report:")
print("  • Baseline accuracy: {:.1f}%".format(baseline_metrics['accuracy']*100))
print("  • Enhanced accuracy: {:.1f}%".format(enhanced_metrics['accuracy']*100))
print("  • Improvement: {:+.1f} percentage points".format((enhanced_metrics['accuracy'] - baseline_metrics['accuracy'])*100))
print("  • Statistical significance: Compare F1 scores and AUC")