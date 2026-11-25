"""Test-suite setup: the network is blocked for every test (P4, PHI-174).

Nothing in this project may reach the network at run time, and no test may
depend on it (NEW-09). ``tests/netguard/sitecustomize.py`` does the blocking;
see its notes. It is switched on here, before any test module is imported,
for this process and for every Python program the tests start.
"""
import os
import sys
from pathlib import Path

NETGUARD = Path(__file__).resolve().parent / "netguard"

# Programs started by tests: Python imports `sitecustomize` from PYTHONPATH.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(NETGUARD)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

# This process.
sys.path.insert(0, str(NETGUARD))
import sitecustomize as _netguard  # noqa: E402

_netguard.block()
