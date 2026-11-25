"""Pin the TYPE of every config value against YAML round-trip drift.

Phase 3 proved the YAML loader reproduced the old Python configs value-for-value
and type-for-type -- but that proof died with those modules. This test is what
survives it.

It catches the failure modes YAML makes easy and quiet:

  * writing ``1e-3`` instead of ``0.001`` -- PyYAML implements YAML 1.1, whose
    float pattern requires a decimal point, so ``1e-3`` loads as a **str** and
    silently poisons the optimiser.
  * unquoting a date -- bare ``2023-12-31`` loads as a ``datetime.date``, not a
    str, and every path built from it changes shape.
  * adding a tuple-valued key without registering it in ``loader._TUPLE_KEYS``,
    leaving statsmodels a list where it expects ``(p, d, q)``.

The key SET is asserted too, so a new config key fails here until someone makes
a deliberate decision about its type.
"""
import datetime
from pathlib import Path

from src.config.loader import load_config

# Sentinel: value must be some pathlib.Path subclass (WindowsPath / PosixPath).
_PATH = "a pathlib.Path"

EXPECTED_TYPES = {
    "classification": {
        "TICKER": str,
        "START_DATE": str,
        "END_DATE": str,
        "TARGET": str,
        "ARTICLE_FILTER": str,
        "FINBERT_MODEL": str,
        "COMPANY_KEYWORDS": dict,
        "LAG_DAYS": list,
        "SENTIMENT_KEYWORDS": list,
        "EXCLUDE_FEATURES": list,
        "INTERVAL_LEVEL": float,
        "INTERVAL_RESAMPLES": int,
        "INTERVAL_SEED": int,
        "MODEL_TYPE": str,
        "MODEL_PARAMS": dict,
        "TEST_SIZE": float,
        "VALIDATION_SIZE": float,
        "SPLIT_LEFTOVER": str,
        # derived in the loader, never serialised
        "NEWS_FILE": str,
        "PRICE_FILE": str,
        "ARTICLE_SCORES_FILE": str,
        "DAILY_SENTIMENT_FILE": str,
        "NEWS_CACHE_DIR": _PATH,
        "RAW_NEWS_FILE": str,
    },
    "regression": {
        "TICKER": str,
        "START_DATE": str,
        "END_DATE": str,
        "N_STEPS": int,
        "LOOKUP_STEP": int,
        "FEATURE_COLUMNS": list,
        "TEST_SIZE": float,
        "VALIDATION_SIZE": float,
        "SPLIT_LEFTOVER": str,
        "N_LAYERS": int,
        "LAYER_SIZE": int,
        "LAYER_TYPE": str,
        "DROPOUT_RATE": float,
        "SEED": int,
        "BATCH_SIZE": int,
        "EPOCHS": int,
        "OPTIMIZER": str,
        "LEARNING_RATE": float,
        "EARLY_STOPPING": bool,
        "PATIENCE": int,
        "REPRODUCE_TOLERANCE_DOLLARS": float,
        "PRICE_REPAIR": dict,
        "PRICE_FILE": str,
        "SARIMA_ORDER": tuple,
        "SARIMA_SEASONAL_ORDER": tuple,
        "EXPERIMENTS": list,
    },
}


def test_config_value_types():
    for namespace, expected in EXPECTED_TYPES.items():
        cfg = load_config(namespace)
        actual_keys = {name for name in vars(cfg) if name.isupper()}

        assert actual_keys == set(expected), (
            f"{namespace}: config key set drifted. "
            f"missing={sorted(set(expected) - actual_keys)} "
            f"unexpected={sorted(actual_keys - set(expected))}. "
            "Add the new key here with its intended type."
        )

        for name, want in expected.items():
            value = getattr(cfg, name)
            if want is _PATH:
                assert isinstance(value, Path), (
                    f"{namespace}.{name} should be a pathlib.Path, "
                    f"got {type(value).__name__}"
                )
                continue
            # Exact type, not isinstance: isinstance(True, int) is True, so an
            # accidental bool would otherwise pass an int check.
            assert type(value) is want, (
                f"{namespace}.{name} should be {want.__name__}, "
                f"got {type(value).__name__} ({value!r})"
            )

    # Targeted regressions for the two traps that are silent rather than loud.
    classification = load_config("classification")
    regression = load_config("regression")

    for cfg, name in ((classification, "classification"), (regression, "regression")):
        for key in ("START_DATE", "END_DATE"):
            assert not isinstance(getattr(cfg, key), (datetime.date, datetime.datetime)), (
                f"{name}.{key} parsed as a date object -- quote it in config.yaml"
            )

    assert regression.LEARNING_RATE == 0.001, "learning rate value drifted"
    assert not isinstance(regression.LEARNING_RATE, str), (
        "LEARNING_RATE parsed as a string -- YAML 1.1 needs 0.001, not 1e-3"
    )

    # Element types inside the containers.
    assert all(type(k) is str for k in classification.SENTIMENT_KEYWORDS)
    assert all(type(n) is int for n in classification.LAG_DAYS)
    assert all(type(c) is str for c in regression.FEATURE_COLUMNS)
    assert all(type(n) is int for n in regression.SARIMA_ORDER)
    assert all(type(n) is int for n in regression.SARIMA_SEASONAL_ORDER)
    assert all(type(e) is dict for e in regression.EXPERIMENTS)
