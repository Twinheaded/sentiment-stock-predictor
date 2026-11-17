"""Tests for P3's classification follow-ups (PHI-173, Phase A).

Written before the fixes. Everything except the last test runs on made-up
data, so no model type other than the configured one ever sees real test days.

  * AUD-014: evaluation survives truth and predictions that hold one class
  * AUD-016: another supported model type works; the forest's settings stay
  * AUD-019: the printed comparison is the paired interval and the PHI-172
    verdict, with no hard-coded threshold and never the word "significantly"
  * the exploratory run's switch: `exclude_features`, empty by default
"""
import contextlib
import io
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config.loader import load_config
from src.evaluation.comparison import (
    VERDICT_HELPS,
    VERDICT_NOTHING,
    compare_models,
    format_comparison,
)
from src.features.engineering import StockFeatureEngineer
from src.models.classification import SUPPORTED_MODEL_TYPES, StockClassifier
from src.models.experiment import create_classifier, model_params_for

_ROOT = Path(__file__).resolve().parents[1]


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _made_up(n=80, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (X[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return X, y


def _trained(model_type="random_forest"):
    X, y = _made_up()
    model = StockClassifier(model_type=model_type)
    _quiet(model.create_model)
    _quiet(model.train, X, y)
    return model, X, y


# --- AUD-014 -----------------------------------------------------------------

def test_evaluate_survives_one_class_truth_and_predictions():
    """All test days up, and a model that only ever says up."""
    X, _ = _made_up()
    all_up = np.ones(len(X), dtype=int)
    model = StockClassifier()
    _quiet(model.create_model)
    _quiet(model.train, X, all_up)          # can only predict class 1

    metrics = _quiet(model.evaluate, X[:10], np.ones(10, dtype=int))

    cm = metrics["confusion_matrix"]
    assert cm.shape == (2, 2)
    assert cm.tolist() == [[0, 0], [0, 10]]      # 10 true up, all called up
    assert metrics["accuracy"] == 1.0
    # AUC needs both classes in the truth. It is undefined here, not 0.5.
    assert math.isnan(metrics["auc"])
    assert metrics["specificity"] == 0


def test_evaluate_survives_one_class_truth_with_a_two_class_model():
    """The audit's probe: the confusion matrix came back 1x1 and ravel() failed."""
    model, X, _ = _trained()
    truth = np.zeros(12, dtype=int)
    metrics = _quiet(model.evaluate, X[:12], truth)
    cm = metrics["confusion_matrix"]
    assert cm.shape == (2, 2)
    assert cm[1].tolist() == [0, 0]              # no true "up" rows
    assert int(cm.sum()) == 12
    assert math.isnan(metrics["auc"])


def test_evaluate_is_unchanged_on_ordinary_two_class_data():
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

    model, X, y = _trained()
    metrics = _quiet(model.evaluate, X, y)
    pred = model.predict(X)
    assert metrics["accuracy"] == accuracy_score(y, pred)
    assert metrics["confusion_matrix"].tolist() == confusion_matrix(y, pred).tolist()
    assert metrics["auc"] == roc_auc_score(y, model.predict_proba(X)[:, 1])


# --- AUD-016 -----------------------------------------------------------------

def test_model_params_are_kept_per_model_type():
    cfg = load_config("classification")
    assert set(cfg.MODEL_PARAMS) == set(SUPPORTED_MODEL_TYPES)
    assert cfg.MODEL_TYPE == "random_forest"
    # The forest's settings did not change.
    assert model_params_for(cfg) == {
        "n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5}


def test_configured_forest_is_built_exactly_as_before():
    cfg = load_config("classification")
    model = _quiet(create_classifier, cfg)
    params = model.model.get_params()
    assert type(model.model).__name__ == "RandomForestClassifier"
    assert params["n_estimators"] == 100
    assert params["max_depth"] == 10
    assert params["min_samples_leaf"] == 5
    assert params["min_samples_split"] == 5
    assert params["class_weight"] == "balanced"
    assert params["random_state"] == 42


@pytest.mark.parametrize("model_type", sorted(SUPPORTED_MODEL_TYPES))
def test_every_supported_model_type_works_from_the_config(model_type):
    """Made-up data only: no other model type is run on the real test set."""
    cfg = load_config("classification", overrides={"model_type": model_type})
    X, y = _made_up()
    model = _quiet(create_classifier, cfg)
    _quiet(model.train, X[:60], y[:60], X[60:70], y[60:70])
    metrics = _quiet(model.evaluate, X[70:], y[70:])
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert model.predict_proba(X[70:]).shape == (10, 2)


def test_an_unsupported_model_type_is_named_in_the_error():
    cfg = load_config("classification", overrides={"model_type": "perceptron"})
    with pytest.raises(ValueError, match="perceptron"):
        create_classifier(cfg)


# --- AUD-019 -----------------------------------------------------------------

def test_compare_models_gives_the_interval_and_the_rule():
    y = np.array([1, 0] * 200)
    baseline = np.zeros(400, dtype=int)            # 50% right
    enhanced = y.copy()                            # 100% right
    summary = compare_models(y, baseline, enhanced, n_resamples=500, seed=1)
    assert summary["baseline_accuracy"] == 0.5
    assert summary["enhanced_accuracy"] == 1.0
    assert summary["majority_accuracy"] == 0.5
    assert summary["interval"]["low"] > 0
    assert summary["verdict"] == VERDICT_HELPS

    same = compare_models(y, baseline, baseline, n_resamples=500, seed=1)
    assert same["verdict"] == VERDICT_NOTHING


def test_printed_comparison_states_interval_and_verdict_without_overclaiming():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    baseline = rng.integers(0, 2, 300)
    enhanced = rng.integers(0, 2, 300)
    summary = compare_models(y, baseline, enhanced, n_resamples=500, seed=42)
    text = "\n".join(format_comparison(summary))
    assert "95% interval" in text
    assert "points" in text
    assert summary["verdict"] in text.lower()
    assert "majority" in text.lower() or "always guessing" in text.lower()
    assert "significant" not in text.lower()


def test_main_has_no_threshold_verdict_left():
    source = (_ROOT / "main.py").read_text(encoding="utf-8")
    assert "significantly" not in source.lower()
    assert "f1_diff > 0.01" not in source
    assert "IMPROVED" not in source


def test_train_models_prints_the_rule_based_verdict():
    """End to end on the configured (headline) run. Needs the local slice."""
    cfg = load_config("classification")
    if not (os.path.exists(cfg.PRICE_FILE)
            and os.path.exists(cfg.DAILY_SENTIMENT_FILE)):
        pytest.skip("the FNSPID price file is not on this machine")
    result = subprocess.run(
        [sys.executable, "main.py", "train-models"],
        cwd=_ROOT, capture_output=True, timeout=600,
    )
    out = result.stdout.decode("utf-8", "replace")
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-500:]
    assert "significant" not in out.lower()
    assert "95% interval" in out
    assert ("Verdict: " + VERDICT_NOTHING in out) or ("Verdict: " + VERDICT_HELPS in out)


# --- the exploratory run's switch --------------------------------------------

DOLLAR_LEVEL = ["prev_Open", "prev_High", "prev_Low", "prev_Close",
                "prev_SMA_10", "prev_EMA_20"]


def _merged_frame(n_days=80):
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    close = 50 + np.cumsum(rng.normal(0, 0.5, n_days))
    open_ = close + rng.normal(0, 0.3, n_days)
    return pd.DataFrame({
        "Date": dates, "Open": open_,
        "High": np.maximum(open_, close) + 0.2,
        "Low": np.minimum(open_, close) - 0.2,
        "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n_days).astype(float),
        "sentiment_score": rng.uniform(-1, 1, n_days),
        "news_count": rng.integers(1, 6, n_days),
    })


def test_exclude_features_is_empty_by_default():
    cfg = load_config("classification")
    assert cfg.EXCLUDE_FEATURES == []
    _, features, _ = StockFeatureEngineer().build_feature_table(_merged_frame())
    assert len(features) == 28


def test_excluding_the_dollar_level_features_leaves_12_and_22():
    merged = _merged_frame()
    full_table, full, full_counts = StockFeatureEngineer().build_feature_table(merged)
    table, features, counts = StockFeatureEngineer(
        exclude_features=DOLLAR_LEVEL).build_feature_table(merged)

    assert len(features) == 22
    assert features == [name for name in full if name not in DOLLAR_LEVEL]
    assert not (set(DOLLAR_LEVEL) & set(table.columns))
    assert "prev_Volume" in features and "prev_Momentum_5" in features

    cfg = load_config("classification")
    baseline = [name for name in features
                if not any(word in name.lower() for word in cfg.SENTIMENT_KEYWORDS)]
    assert len(baseline) == 12

    # The same days and the same labels: only columns were removed.
    assert counts == full_counts
    assert list(table["Date"]) == list(full_table["Date"])
    assert list(table["target"]) == list(full_table["target"])
    pd.testing.assert_frame_equal(table[features], full_table[features])


def test_excluding_an_unknown_feature_is_an_error():
    with pytest.raises(ValueError, match="prev_Clsoe"):
        StockFeatureEngineer(exclude_features=["prev_Clsoe"]).build_feature_table(
            _merged_frame())
