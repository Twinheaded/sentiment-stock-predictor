"""Regression guard for M1 (console encoding).

It locks in the environment fix so a later restructure cannot silently undo
it. M0's two guards for reading an API key from the environment left in P5
(PHI-175) together with the key: the project now needs no credentials.
"""
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]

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
