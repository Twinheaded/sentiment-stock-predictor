"""
Classification Models Module

This module implements multiple classification algorithms for binary stock
price movement prediction (up/down).

Algorithms:
- Logistic Regression (baseline)
- Random Forest
- XGBoost
- (Optional) Neural Network

Task 3: Feature Engineering & Modeling (5 marks)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.utils import class_weight
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")


class StockClassifier:
    """
    Binary classification for stock price movement prediction.
    """
    
    def __init__(self, model_type: str = 'random_forest', random_state: int = 42):
        """
        Initialize classifier.
        
        Args:
            model_type: 'logistic', 'random_forest', or 'xgboost'
            random_state: Random seed
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.feature_importance = None
        
    def create_model(
        self,
        handle_imbalance: bool = True,
        **kwargs
    ):
        """
        Create and configure the model.
        
        Args:
            handle_imbalance: Whether to handle class imbalance
            **kwargs: Additional model parameters
        """
        print(f"Creating {self.model_type} model...")
        
        if self.model_type == 'logistic':
            if handle_imbalance:
                self.model = LogisticRegression(
                    class_weight='balanced',
                    random_state=self.random_state,
                    max_iter=1000,
                    **kwargs
                )
            else:
                self.model = LogisticRegression(
                    random_state=self.random_state,
                    max_iter=1000,
                    **kwargs
                )
        
        elif self.model_type == 'random_forest':
            if handle_imbalance:
                self.model = RandomForestClassifier(
                    class_weight='balanced',
                    n_estimators=kwargs.get('n_estimators', 100),
                    max_depth=kwargs.get('max_depth', 10),
                    min_samples_split=kwargs.get('min_samples_split', 5),
                    min_samples_leaf=kwargs.get('min_samples_leaf', 2),
                    random_state=self.random_state,
                    n_jobs=-1
                )
            else:
                self.model = RandomForestClassifier(
                    n_estimators=kwargs.get('n_estimators', 100),
                    max_depth=kwargs.get('max_depth', 10),
                    random_state=self.random_state,
                    n_jobs=-1
                )
        
        elif self.model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not installed. Use 'logistic' or 'random_forest'")
            
            params = {
                'objective': 'binary:logistic',
                'max_depth': kwargs.get('max_depth', 6),
                'learning_rate': kwargs.get('learning_rate', 0.1),
                'n_estimators': kwargs.get('n_estimators', 100),
                'subsample': kwargs.get('subsample', 0.8),
                'colsample_bytree': kwargs.get('colsample_bytree', 0.8),
                'random_state': self.random_state,
                'n_jobs': -1
            }
            
            if handle_imbalance:
                # Calculate scale_pos_weight for imbalanced data
                # This will be set during training
                params['scale_pos_weight'] = 1  # Will update in fit()
            
            self.model = xgb.XGBClassifier(**params)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        print(f"  ✓ {self.model_type} model created")
        
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True
    ):
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (for XGBoost early stopping)
            y_val: Validation labels
            verbose: Whether to print progress
        """
        if self.model is None:
            self.create_model()
        
        if verbose:
            print(f"\nTraining {self.model_type} model...")
            print(f"  Training samples: {len(X_train)}")
            print(f"  Features: {X_train.shape[1]}")
        
        # Handle class imbalance for XGBoost
        if self.model_type == 'xgboost' and hasattr(self.model, 'scale_pos_weight'):
            neg_count = np.sum(y_train == 0)
            pos_count = np.sum(y_train == 1)
            scale_pos_weight = neg_count / pos_count
            self.model.set_params(scale_pos_weight=scale_pos_weight)
            if verbose:
                print(f"  Scale pos weight: {scale_pos_weight:.2f}")
        
        # Train with early stopping for XGBoost
        if self.model_type == 'xgboost' and X_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)
        
        if verbose:
            print(f"  ✓ Model trained")
        
        # Extract feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = self.model.feature_importances_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features
            
        Returns:
            Binary predictions (0 or 1)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Features
            
        Returns:
            Probabilities for each class
        """
        return self.model.predict_proba(X)
    
    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        set_name: str = "Test"
    ) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Features
            y: True labels
            set_name: Name of the dataset (for printing)
            
        Returns:
            Dictionary of metrics
        """
        print(f"\n{set_name} Set Evaluation:")
        print("-" * 50)
        
        # Predictions
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        
        try:
            auc = roc_auc_score(y, y_proba)
        except:
            auc = 0.5
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Print metrics
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC AUC:   {auc:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(f"  TN: {tn:4d}  |  FP: {fp:4d}")
        print(f"  FN: {fn:4d}  |  TP: {tp:4d}")
        
        # Additional metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        print(f"\nAdditional Metrics:")
        print(f"  Specificity (True Negative Rate): {specificity:.4f}")
        print(f"  Negative Predictive Value:        {npv:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'confusion_matrix': cm,
            'specificity': specificity
        }
    
    def get_feature_importance(
        self,
        feature_names: list,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Get feature importance rankings.
        
        Args:
            feature_names: List of feature names
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.feature_importance is None:
            print("Feature importance not available for this model")
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.feature_importance
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop {top_n} Most Important Features:")
        print("-" * 50)
        for idx, row in importance_df.head(top_n).iterrows():
            print(f"  {row['feature']:30s}: {row['importance']:.4f}")
        
        return importance_df


def compare_models(
    models: Dict[str, StockClassifier],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Compare performance of multiple models.
    
    Args:
        models: Dictionary of {model_name: trained_classifier}
        X_test: Test features
        y_test: Test labels
        
    Returns:
        DataFrame with comparison results
    """
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    results = []
    
    for name, model in models.items():
        print(f"\n{name}:")
        metrics = model.evaluate(X_test, y_test, set_name="Test")
        metrics['model'] = name
        results.append(metrics)
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame([
        {
            'Model': r['model'],
            'Accuracy': r['accuracy'],
            'Precision': r['precision'],
            'Recall': r['recall'],
            'F1 Score': r['f1'],
            'ROC AUC': r['auc']
        }
        for r in results
    ])
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(comparison_df.to_string(index=False))
    
    # Identify best model
    best_by_f1 = comparison_df.loc[comparison_df['F1 Score'].idxmax(), 'Model']
    best_by_auc = comparison_df.loc[comparison_df['ROC AUC'].idxmax(), 'Model']
    
    print(f"\n🏆 Best Model by F1 Score: {best_by_f1}")
    print(f"🏆 Best Model by ROC AUC:  {best_by_auc}")
    
    return comparison_df


def create_baseline_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Tuple[StockClassifier, Dict]:
    """
    Create a simple baseline model (Logistic Regression).
    
    Returns:
        Tuple of (trained_model, test_metrics)
    """
    print("\n" + "="*70)
    print("BASELINE MODEL (Logistic Regression)")
    print("="*70)
    
    baseline = StockClassifier(model_type='logistic')
    baseline.create_model(handle_imbalance=True)
    baseline.train(X_train, y_train)
    
    metrics = baseline.evaluate(X_test, y_test)
    
    return baseline, metrics


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("CLASSIFICATION MODELS MODULE - TEST")
    print("="*70)
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randint(0, 2, n_samples)
    
    X_test = np.random.randn(200, n_features)
    y_test = np.random.randint(0, 2, 200)
    
    # Test Logistic Regression
    print("\nTesting Logistic Regression...")
    lr_model = StockClassifier(model_type='logistic')
    lr_model.create_model()
    lr_model.train(X_train, y_train)
    lr_model.evaluate(X_test, y_test)
    
    # Test Random Forest
    print("\nTesting Random Forest...")
    rf_model = StockClassifier(model_type='random_forest')
    rf_model.create_model()
    rf_model.train(X_train, y_train)
    rf_model.evaluate(X_test, y_test)
    
    print("\n✓ Classification models test complete!")