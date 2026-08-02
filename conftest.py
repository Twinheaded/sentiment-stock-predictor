"""Pytest path shim.

The regression modules currently live in ``regression_model_predict_stock_price/``
but the tests import them by bare name (``import data_processor``, ``import config``),
which is the historical top-level layout. Rather than hardcode the current package
path into the tests -- which the upcoming restructure (M3) would break -- we put the
relevant source directories on ``sys.path`` here so the bare imports resolve wherever
the modules end up living.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent

# Repo root (for ``import main`` etc.) and the regression package dir (for the
# tests' bare ``import data_processor`` / ``import config``).
for _candidate in (_ROOT, _ROOT / "regression_model_predict_stock_price"):
    _entry = str(_candidate)
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
