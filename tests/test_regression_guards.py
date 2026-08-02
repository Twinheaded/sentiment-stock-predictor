"""Regression guards for M0 (credential loading) and M1 (console encoding).

These lock in the security and environment fixes so a later restructure cannot
silently undo them. They are deliberately narrow -- one behaviour each.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

# A throwaway placeholder value -- never a real credential.
_DUMMY_KEY = "DUMMY_TEST_KEY_DO_NOT_USE"


# --- M0: credential loading -------------------------------------------------

def test_credential_present_is_resolved(monkeypatch):
    """A key present in the environment is returned by check_api_keys()."""
    import main

    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", _DUMMY_KEY)
    assert main.check_api_keys() == _DUMMY_KEY


def test_credential_missing_raises_named_error(monkeypatch):
    """A missing key exits with a named error (SystemExit), not a traceback."""
    import main

    monkeypatch.delenv("ALPHA_VANTAGE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main.check_api_keys()


# --- M1: console encoding ---------------------------------------------------

def test_entrypoint_survives_piped_output():
    """main.py must run to completion (exit 0) with output captured/redirected.

    This is the exact surface that crashed pre-M1: printing the '✓' status glyph
    through a cp1252 pipe raised UnicodeEncodeError. PYTHONUTF8/PYTHONIOENCODING
    are cleared so the entry point's own encoding fix -- not an external helper --
    is what carries it.
    """
    env = {k: v for k, v in os.environ.items()}
    env.pop("PYTHONUTF8", None)
    env.pop("PYTHONIOENCODING", None)

    result = subprocess.run(
        [sys.executable, "main.py", "train-models"],
        cwd=_ROOT,
        capture_output=True,
        env=env,
        timeout=600,
    )

    assert result.returncode == 0, (
        f"entry point exited {result.returncode} with piped output. "
        f"stderr tail: {result.stderr.decode('utf-8', 'replace')[-500:]}"
    )
    # The status glyph must have survived the pipe as valid UTF-8.
    assert "✓".encode("utf-8") in result.stdout
