"""P4 (PHI-174) Phase D: the one command, the reference log, and hygiene.

Written before the code.

* ``reproduce`` reports a match against a matching reference log and a
  mismatch against an altered one.
* A reference log can only be written from a clean tree.
* ``analyze-sentiment`` doesn't rewrite its tracked stats file when only the
  timings changed.
* The suite's network guard fails a test that opens a connection.
"""
import copy
import os
import socket
import subprocess
import sys

import pytest

from src.config.paths import REPO_ROOT


def _classification_log():
    model = {"accuracy": 0.5, "precision": 0.5, "recall": 0.4, "f1": 0.44,
             "auc": 0.51, "specificity": 0.6, "confusion_matrix": [[3, 2], [3, 2]]}
    return {
        "verb": "train-models", "status": "finished",
        "git_commit": "a" * 40, "git_dirty": False,
        "inputs": {"data/raw/fnspid/prices/KO.csv": {"sha256": "k" * 64, "bytes": 10},
                   "data/processed/daily_sentiment_KO.csv": {"sha256": "d" * 64,
                                                             "bytes": 20}},
        "seed": {"interval_seed": 42, "model_random_state": 42},
        "metrics": {
            "samples": {"train": 30, "validation": 5, "test": 10},
            "test_days": 10, "test_window": {"first": "2023-01-03", "last": "2023-01-17"},
            "up_days_share_in_test": 0.5, "trading_days": 60,
            "features": {"baseline": 18, "sentiment": 10},
            "baseline": dict(model), "enhanced": dict(model, accuracy=0.6),
            "comparison": {"baseline_accuracy": 0.5, "enhanced_accuracy": 0.6,
                           "majority_accuracy": 0.5, "n_days": 10,
                           "interval": {"difference": 0.1, "low": -0.1, "high": 0.3}},
            "verdict": "no measurable effect",
        },
    }


def _regression_log():
    return {
        "verb": "regression-predict", "status": "finished",
        "git_commit": "a" * 40, "git_dirty": False,
        "inputs": {"data/raw/fnspid/prices/IBM.csv": {"sha256": "i" * 64, "bytes": 30}},
        "seed": {"seed": 42},
        "metrics": {
            "samples": {"train": 660, "validation": 69, "test": 185,
                        "given_up_at_each_boundary": 4},
            "scaler_fit_rows": 724,
            "training": {"epochs_run": 18, "kept_weights_from_epoch": 13,
                         "lowest_validation_loss": 0.001},
            "test_dollars": {"mae": 2.65, "rmse": 3.31, "samples": 185,
                             "forecast_days": 5, "mae_by_day": [1.8, 2.2, 2.4, 3.1, 3.8],
                             "rmse_by_day": [2.3, 2.7, 2.9, 3.7, 4.5]},
            "naive_forecast_test_dollars": {
                "mae": 1.96, "rmse": 2.5, "samples": 185, "forecast_days": 5,
                "mae_by_day": [1.0, 1.5, 2.0, 2.4, 2.8],
                "rmse_by_day": [1.3, 1.9, 2.4, 2.9, 3.4]},
            "forecast": {"forecast_dates": ["2023-12-29"], "forecast_dollars": [160.7]},
        },
    }


CLEAN = {"git_commit": "a" * 40, "git_dirty": False, "git_changed_files": []}


def _result():
    from src.reproduce import summarise

    return summarise(_classification_log(), _regression_log())


def _reference(**changes):
    from src.reproduce import build_reference

    settings = dict(git=CLEAN, command="python main.py reproduce --write-reference",
                    environment={"python": "3.12.10"}, tolerance_dollars=0.01)
    settings.update(changes)
    return build_reference(_result(), **settings)


# --- match and mismatch -------------------------------------------------------

def test_the_same_numbers_are_a_match():
    from src.reproduce import compare

    outcome = compare(_result(), _reference())
    assert outcome["match"] is True
    assert outcome["sections"]["inputs"]["status"] == "identical"
    assert outcome["sections"]["classification"]["status"] == "identical"
    assert outcome["sections"]["forecaster"]["status"] == "identical"
    assert outcome["sections"]["forecaster"]["largest_difference_dollars"] == 0.0


def test_an_altered_classification_number_is_a_mismatch_and_is_named():
    from src.reproduce import compare

    reference = _reference()
    reference["classification"]["enhanced"]["accuracy"] = 0.6000001
    outcome = compare(_result(), reference)
    assert outcome["match"] is False
    section = outcome["sections"]["classification"]
    assert section["status"] == "mismatch"
    assert [d["field"] for d in section["differences"]] == ["enhanced.accuracy"]
    assert section["differences"][0]["reference"] == 0.6000001
    assert section["differences"][0]["this_run"] == 0.6
    # The other sections still match.
    assert outcome["sections"]["forecaster"]["status"] == "identical"


def test_classification_has_no_tolerance():
    """Classification must be identical; a tiny difference is a mismatch."""
    from src.reproduce import compare

    reference = _reference()
    reference["classification"]["baseline"]["auc"] += 1e-12
    assert compare(_result(), reference)["match"] is False


def test_a_forecaster_difference_inside_the_tolerance_is_a_match_and_is_stated():
    from src.reproduce import compare

    reference = _reference()
    reference["forecaster"]["dollars"]["test_dollars"]["mae"] += 0.004
    outcome = compare(_result(), reference)
    assert outcome["match"] is True
    section = outcome["sections"]["forecaster"]
    assert section["status"] == "within tolerance"
    assert section["largest_difference_dollars"] == pytest.approx(0.004)
    assert section["tolerance_dollars"] == 0.01


def test_a_forecaster_difference_outside_the_tolerance_is_a_mismatch():
    from src.reproduce import compare

    reference = _reference()
    reference["forecaster"]["dollars"]["test_dollars"]["mae_by_day"][2] += 0.02
    outcome = compare(_result(), reference)
    assert outcome["match"] is False
    section = outcome["sections"]["forecaster"]
    assert section["status"] == "mismatch"
    assert [d["field"] for d in section["differences"]] == ["test_dollars.mae_by_day[2]"]


def test_a_different_forecaster_sample_count_is_a_mismatch_whatever_the_tolerance():
    from src.reproduce import compare

    reference = _reference(tolerance_dollars=1000.0)
    reference["forecaster"]["exact"]["samples"]["test"] = 186
    outcome = compare(_result(), reference)
    assert outcome["match"] is False
    assert outcome["sections"]["forecaster"]["differences"][0]["field"] == "samples.test"


def test_a_different_input_file_is_a_mismatch():
    from src.reproduce import compare

    reference = _reference()
    reference["inputs"]["data/raw/fnspid/prices/IBM.csv"] = "x" * 64
    outcome = compare(_result(), reference)
    assert outcome["match"] is False
    assert outcome["sections"]["inputs"]["status"] == "mismatch"


def test_a_missing_field_is_a_mismatch_not_a_crash():
    from src.reproduce import compare

    reference = _reference()
    del reference["classification"]["verdict"]
    reference["forecaster"]["dollars"]["test_dollars"]["mae_by_day"].pop()
    outcome = compare(_result(), reference)
    assert outcome["match"] is False


def test_the_printed_result_says_match_or_mismatch():
    from src.reproduce import compare, format_comparison

    reference = _reference()
    text = "\n".join(format_comparison(compare(_result(), reference), reference))
    assert "RESULT: MATCH" in text and "MISMATCH" not in text

    altered = copy.deepcopy(reference)
    altered["classification"]["verdict"] = "sentiment helps"
    text = "\n".join(format_comparison(compare(_result(), altered), altered))
    assert "RESULT: MISMATCH" in text
    assert "verdict" in text


# --- the reference log --------------------------------------------------------

def test_the_reference_names_its_commit_and_a_clean_tree():
    reference = _reference()
    assert reference["produced_by"]["git_commit"] == "a" * 40
    assert reference["produced_by"]["git_dirty"] is False
    assert reference["tolerance_dollars"] == 0.01
    assert reference["inputs"]["data/raw/fnspid/prices/KO.csv"] == "k" * 64


@pytest.mark.parametrize("git", [
    {"git_commit": "a" * 40, "git_dirty": True, "git_changed_files": ["M main.py"]},
    {"git_commit": None, "git_dirty": None, "git_changed_files": None},
])
def test_a_reference_is_refused_from_a_changed_or_unknown_tree(git):
    with pytest.raises(ValueError, match="clean"):
        _reference(git=git)


def test_a_reference_is_refused_when_a_run_did_not_finish():
    from src.reproduce import summarise

    failed = _regression_log()
    failed["status"] = "failed"
    with pytest.raises(ValueError, match="finish"):
        summarise(_classification_log(), failed)


def test_reproduce_is_a_verb_and_the_tolerance_is_in_the_config():
    from src.config.loader import load_config

    assert load_config("regression").REPRODUCE_TOLERANCE_DOLLARS > 0
    source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
    assert '"reproduce"' in source and "--write-reference" in source


# --- analyze-sentiment and its tracked stats file (NEW-07) --------------------

def _scoring_result(seconds):
    return {"ticker": "KO", "total_seconds": seconds,
            "scoring": {"titles": 100, "seconds": seconds,
                        "distinct_titles_per_second": 100 / seconds},
            "articles": {"days_with_news": 50},
            "daily_file_sha256": "d" * 64}


def test_unchanged_scores_with_new_timings_do_not_change_the_stats():
    import main

    stats, changed = main.merge_scoring_stats({}, _scoring_result(10.0), check=False)
    assert changed is True
    again, changed = main.merge_scoring_stats(stats, _scoring_result(12.5), check=False)
    assert changed is False
    assert again == stats                       # the old timings are kept


def test_a_changed_score_file_does_change_the_stats():
    import main

    stats, _ = main.merge_scoring_stats({}, _scoring_result(10.0), check=False)
    different = _scoring_result(12.5)
    different["daily_file_sha256"] = "e" * 64
    updated, changed = main.merge_scoring_stats(stats, different, check=False)
    assert changed is True
    assert updated["KO"]["daily_file_sha256"] == "e" * 64
    assert updated["KO"]["total_seconds"] == 12.5


def test_a_repeat_check_with_the_same_outcome_does_not_change_the_stats():
    import main

    stats, _ = main.merge_scoring_stats({}, _scoring_result(10.0), check=False)
    checked = dict(_scoring_result(11.0), repeat_check={"scores_identical": True})
    stats, changed = main.merge_scoring_stats(stats, checked, check=True)
    assert changed is True                      # the first check is recorded
    assert stats["KO"]["repeat_check_seconds"] == 11.0
    again = dict(_scoring_result(13.0), repeat_check={"scores_identical": True})
    kept, changed = main.merge_scoring_stats(stats, again, check=True)
    assert changed is False and kept == stats
    failed = dict(_scoring_result(13.0), repeat_check={"scores_identical": False})
    _, changed = main.merge_scoring_stats(stats, failed, check=True)
    assert changed is True


# --- the suite's network guard (NEW-09) ---------------------------------------

def test_opening_a_connection_inside_a_test_is_refused():
    with pytest.raises(OSError, match="network blocked"):
        socket.create_connection(("192.0.2.1", 80), timeout=1)
    with pytest.raises(OSError, match="network blocked"):
        socket.getaddrinfo("example.invalid", 443)


def test_a_connection_to_this_machine_is_still_allowed():
    """Only the outside network is blocked: some libraries talk to themselves
    over the loopback address."""
    server = socket.socket()
    try:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.create_connection(server.getsockname(), timeout=2)
        client.close()
    finally:
        server.close()


def test_a_test_that_opens_a_connection_fails():
    """Run the probe file (not collected normally) and expect it to fail."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/network_probe.py", "-q",
         "-p", "no:cacheprovider"],
        cwd=REPO_ROOT, capture_output=True, text=True,
        env=dict(os.environ, PYTHONUTF8="1"))
    assert done.returncode == 1, done.stdout[-1500:]
    assert "1 failed" in done.stdout
    assert "network blocked" in done.stdout


def test_programs_started_by_tests_are_blocked_too():
    done = subprocess.run(
        [sys.executable, "-c",
         "import socket; socket.create_connection(('192.0.2.1', 80), timeout=1)"],
        capture_output=True, text=True)
    assert done.returncode != 0
    assert "network blocked" in done.stderr
