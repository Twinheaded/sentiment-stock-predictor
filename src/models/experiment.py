"""One classification run: baseline against enhanced (P2, PHI-172).

``run_experiment(cfg)`` is the single place that turns a classification
config into trained models and their test-set results. ``main.py
train-models`` prints from it, and ``tools/p2_results.py`` calls it once per
run with a different config, so every reported number comes through the same
code.

The baseline is the same model without the sentiment features.
"""
import os

from src.features.engineering import StockFeatureEngineer, load_and_merge_data
from src.models.classification import StockClassifier


def split_feature_names(feature_names, sentiment_keywords):
    """Return ``(baseline_names, sentiment_names)`` by the config's keywords."""
    sentiment = [name for name in feature_names
                 if any(word in name.lower() for word in sentiment_keywords)]
    baseline = [name for name in feature_names if name not in sentiment]
    return baseline, sentiment


def prepare_data(cfg):
    """Load, merge, build features and split for ``cfg``."""
    for needed, how in (
        (cfg.PRICE_FILE, "build the FNSPID slice (see data/README.md)"),
        (cfg.DAILY_SENTIMENT_FILE, "run `python main.py analyze-sentiment`"),
    ):
        if not os.path.exists(needed):
            raise FileNotFoundError(f"{needed} not found; {how}.")

    merged = load_and_merge_data(
        price_file=cfg.PRICE_FILE,
        sentiment_file=cfg.DAILY_SENTIMENT_FILE,
        start_date=cfg.START_DATE,
        end_date=cfg.END_DATE,
        article_filter=cfg.ARTICLE_FILTER,
    )
    engineer = StockFeatureEngineer(target=cfg.TARGET, lags=cfg.LAG_DAYS)
    data = engineer.prepare_modeling_data(
        merged,
        test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE,
        scale=True,
    )
    return merged, data


def run_experiment(cfg, data=None, verbose=True):
    """Train and evaluate both models. Returns everything a report needs."""
    if data is None:
        _, data = prepare_data(cfg)

    feature_names = data["feature_names"]
    baseline_names, sentiment_names = split_feature_names(
        feature_names, cfg.SENTIMENT_KEYWORDS)
    baseline_index = [i for i, name in enumerate(feature_names)
                      if name in baseline_names]

    inputs = {
        "baseline": (data["X_train"][:, baseline_index],
                     data["X_val"][:, baseline_index],
                     data["X_test"][:, baseline_index]),
        "enhanced": (data["X_train"], data["X_val"], data["X_test"]),
    }
    titles = {"baseline": "Baseline Test", "enhanced": "Enhanced Test"}

    results = {}
    for tag, (x_train, x_val, x_test) in inputs.items():
        model = StockClassifier(model_type=cfg.MODEL_TYPE)
        model.create_model(handle_imbalance=True, **cfg.MODEL_PARAMS)
        model.train(x_train, data["y_train"], x_val, data["y_val"],
                    verbose=verbose)
        metrics = model.evaluate(x_test, data["y_test"], set_name=titles[tag])
        results[tag] = {
            "model": model,
            "metrics": metrics,
            "pred": model.predict(x_test),
            "proba": model.predict_proba(x_test),
            "feature_names": baseline_names if tag == "baseline" else feature_names,
        }

    return {
        "data": data,
        "baseline_features": baseline_names,
        "sentiment_features": sentiment_names,
        "baseline": results["baseline"],
        "enhanced": results["enhanced"],
    }
