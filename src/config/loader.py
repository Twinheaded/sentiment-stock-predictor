"""Unified configuration loader.

Reads ``configs/config.yaml`` and returns a namespace-scoped config object
whose attributes are the UPPER_CASE constant names both pipelines have always
used, so consumers read exactly as they did against the old Python modules.

ORDER MATTERS
-------------
``common`` and the requested namespace are merged FIRST, then any overrides
are applied; derived values are computed last, from the MERGED result, never
from raw YAML. ``PRICE_FILE`` for instance needs the final ``TICKER`` --
computing it before the merge or the overrides would point at the wrong file.

Filesystem paths are never serialised: they are built here from
``src.config.paths``, so they stay repo-root-anchored rather than CWD-relative.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import yaml

from src.config.paths import (
    ARTICLE_SCORES_DIR,
    DAILY_SCORES_DIR,
    FNSPID_NEWS_DIR,
    FNSPID_PRICES_DIR,
    NEWS_CACHE_DIR,
    REPO_ROOT,
)

CONFIG_FILE = REPO_ROOT / "configs" / "config.yaml"

NAMESPACES = ("classification", "regression")

# Values that statsmodels expects as tuples. YAML has no tuple type, so these
# arrive as lists and are coerced back.
_TUPLE_KEYS = ("SARIMA_ORDER", "SARIMA_SEASONAL_ORDER")


class ConfigCollisionError(RuntimeError):
    """A key appeared in both `common` and a namespace."""


def _load_raw(config_file=None):
    path = Path(config_file) if config_file else CONFIG_FILE
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(namespace, config_file=None, overrides=None):
    """Return the merged config for `namespace` as an attribute object.

    Raises ConfigCollisionError if a key is defined in both `common` and the
    namespace -- silently overriding one would be a behaviour change hiding
    inside a config read.

    `overrides` replaces existing keys for one run (for example
    ``{"ticker": "NVDA"}`` for a comparison run). It can't add a key: an
    unknown name raises KeyError, so a typo can't pass silently.
    """
    if namespace not in NAMESPACES:
        raise ValueError(
            f"unknown config namespace {namespace!r}; expected one of {NAMESPACES}")

    raw = _load_raw(config_file)
    common = raw.get("common") or {}
    scoped = raw.get(namespace) or {}

    collisions = sorted(set(common) & set(scoped))
    if collisions:
        raise ConfigCollisionError(
            f"key(s) {collisions} defined in both 'common' and '{namespace}'. "
            "A key belongs in exactly one place; fix configs/config.yaml.")

    # 1. merge
    merged = {key.upper(): value for key, value in {**common, **scoped}.items()}

    for key, value in (overrides or {}).items():
        if key.upper() not in merged:
            raise KeyError(
                f"override {key!r} is not a key of the '{namespace}' config")
        merged[key.upper()] = value

    # 2. coerce types YAML cannot express
    for key in _TUPLE_KEYS:
        if key in merged and isinstance(merged[key], list):
            merged[key] = tuple(merged[key])

    # 3. derive paths FROM THE MERGED VALUES (never from raw YAML)
    if namespace == "classification":
        ticker = merged["TICKER"]
        start, end = merged["START_DATE"], merged["END_DATE"]
        # Inputs: the FNSPID slice (gitignored).
        merged["NEWS_FILE"] = os.path.join(FNSPID_NEWS_DIR, f"{ticker}.csv")
        merged["PRICE_FILE"] = os.path.join(FNSPID_PRICES_DIR, f"{ticker}.csv")
        # Outputs of `analyze-sentiment`.
        merged["ARTICLE_SCORES_FILE"] = os.path.join(
            ARTICLE_SCORES_DIR, f"{ticker}.csv")
        merged["DAILY_SENTIMENT_FILE"] = os.path.join(
            DAILY_SCORES_DIR, f"daily_sentiment_{ticker}.csv")
        # Legacy: only the `collect-news` verb (Alpha Vantage) writes here.
        # Nothing in the pipeline reads it since P2.
        merged["NEWS_CACHE_DIR"] = NEWS_CACHE_DIR
        merged["RAW_NEWS_FILE"] = os.path.join(
            NEWS_CACHE_DIR, f"raw_news_{ticker}_{start}_{end}.csv")

    if namespace == "regression":
        # Since P4 the forecaster reads the committed FNSPID price file, the
        # same folder classification reads.
        merged["PRICE_FILE"] = os.path.join(
            FNSPID_PRICES_DIR, f"{merged['TICKER']}.csv")

    return SimpleNamespace(**merged)
