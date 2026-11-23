"""P4 (PHI-174) Phase A: the price files in the repo.

Written before the files were committed.

* Each committed price file's SHA-256 equals the hash recorded for it, both
  as it sits in the working folder and as git stores it.
* Only those three files are tracked under ``data/raw/fnspid/``.

The recorded hashes live in ``data/raw/fnspid_prices.sha256``. KO's and
NVDA's are checked a second time against the hashes P2 recorded in
``docs/analysis/p2-results-data.json`` before the files were ever committed.
"""
import hashlib
import json
import subprocess

import pytest

from src.config.paths import FNSPID_PRICES_DIR, REPO_ROOT

HASH_FILE = REPO_ROOT / "data" / "raw" / "fnspid_prices.sha256"
PRICE_FILES = ["data/raw/fnspid/prices/IBM.csv",
               "data/raw/fnspid/prices/KO.csv",
               "data/raw/fnspid/prices/NVDA.csv"]


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                          check=True).stdout


def _recorded():
    """``{repo-relative path: sha256}`` from the committed hash file."""
    recorded = {}
    for line in HASH_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            recorded[name.strip().lstrip("*")] = digest
    return recorded


def test_the_hash_file_names_exactly_the_three_price_files():
    assert sorted(_recorded()) == PRICE_FILES


@pytest.mark.parametrize("path", PRICE_FILES)
def test_working_copy_matches_its_recorded_hash(path):
    digest = hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
    assert digest == _recorded()[path]


@pytest.mark.parametrize("path", PRICE_FILES)
def test_git_stores_the_same_bytes(path):
    """What git holds is the file itself, not a line-ending-converted copy."""
    stored = _git("cat-file", "blob", f":{path}")
    assert hashlib.sha256(stored).hexdigest() == _recorded()[path]


@pytest.mark.parametrize("path", PRICE_FILES)
def test_git_never_converts_their_line_endings(path):
    attribute = _git("check-attr", "text", "--", path).decode().strip()
    assert attribute.endswith("text: unset"), attribute


def test_recorded_hashes_agree_with_the_ones_p2_recorded():
    p2 = json.loads((REPO_ROOT / "docs" / "analysis" / "p2-results-data.json")
                    .read_text(encoding="utf-8"))
    seen = {}
    for run in p2["runs"]:
        ticker = run["inputs"]["daily_file"].rsplit("_", 1)[-1].removesuffix(".csv")
        seen[ticker] = run["inputs"]["price_file_sha256"]
    recorded = _recorded()
    assert seen["KO"] == recorded["data/raw/fnspid/prices/KO.csv"]
    assert seen["NVDA"] == recorded["data/raw/fnspid/prices/NVDA.csv"]
    # IBM's hash as written on PHI-174 on 24 Nov 2026, before it was committed.
    assert recorded["data/raw/fnspid/prices/IBM.csv"].startswith("b279e071488ee226")


def test_only_the_three_price_files_are_tracked_under_fnspid():
    tracked = _git("ls-files", "data/raw/fnspid").decode().split()
    assert sorted(tracked) == PRICE_FILES


def test_the_config_paths_point_at_the_committed_files():
    for ticker in ("IBM", "KO", "NVDA"):
        assert (FNSPID_PRICES_DIR / f"{ticker}.csv").is_file()
