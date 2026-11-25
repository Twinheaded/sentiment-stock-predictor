"""Repo-root-anchored filesystem paths.

Every data path is resolved from this file's location, not from the current
working directory. Previously the sequence loader resolved ``"data_cache"``
against CWD, so running from a different directory could silently load a
different file -- and the two copies that existed differed by 28 bytes.
"""
from pathlib import Path

# src/config/paths.py -> src/config -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_INTERIM = REPO_ROOT / "data" / "interim"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"

# Immutable raw caches (see data/raw/).
STOCK_CACHE_DIR = DATA_RAW / "stock_data_cache"
NEWS_CACHE_DIR = DATA_RAW / "sentiment_cache"
SEQUENCE_CACHE_DIR = DATA_RAW / "data_cache"

# FNSPID slice (P1, PHI-171): gitignored, rebuilt by tools/fnspid_slice.py.
FNSPID_NEWS_DIR = DATA_RAW / "fnspid" / "news"
FNSPID_PRICES_DIR = DATA_RAW / "fnspid" / "prices"

# FinBERT scores (P2, PHI-172).
# Per-article scores hold article titles, so they stay gitignored.
ARTICLE_SCORES_DIR = DATA_INTERIM / "finbert_scores"
# One row per trading day, counts and mean scores only: committed.
DAILY_SCORES_DIR = DATA_PROCESSED

# Run logs and plots (P4, PHI-174): one folder per run, gitignored.
RUNS_DIR = REPO_ROOT / "artifacts" / "runs"
