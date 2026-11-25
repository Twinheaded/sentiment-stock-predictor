"""P4 (PHI-174) Phase C: run logs, saved plots, weekday forecast dates.

Written before the code.

* A run log holds every field the issue asks for: git SHA, dirty flag, input
  hashes, config, seed, metrics and runtime.
* The dirty flag is right for a clean tree and for a changed one.
* Plots are saved to files in the run's folder.
* Forecast dates skip weekends (AUD-017).
* Every verb of ``main.py`` that produces a number writes a run log.
"""
import hashlib
import inspect
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.config.loader import load_config  # noqa: E402
from src.config.paths import REPO_ROOT  # noqa: E402

REQUIRED_FIELDS = ["verb", "command", "started", "finished", "runtime_seconds",
                   "git_commit", "git_dirty", "inputs", "config", "seed",
                   "metrics", "plots", "environment", "status"]


def _git(folder, *args):
    return subprocess.run(["git", *args], cwd=folder, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def small_repo(tmp_path):
    """A git repo with one committed file and a runs folder that git ignores."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "prices.csv").write_bytes(b"date,close\n2020-01-02,1.5\n")
    (repo / ".gitignore").write_bytes(b"/artifacts/runs/\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


def _config():
    return SimpleNamespace(TICKER="XYZ", TEST_SIZE=0.2, SARIMA_ORDER=(1, 1, 1),
                           FEATURE_COLUMNS=["Open", "Close"])


# --- the dirty flag ----------------------------------------------------------

def test_dirty_flag_is_false_for_a_clean_tree(small_repo):
    from src.run_log import git_state

    state = git_state(small_repo)
    assert state["git_commit"] == _git(small_repo, "rev-parse", "HEAD")
    assert len(state["git_commit"]) == 40
    assert state["git_dirty"] is False
    assert state["git_changed_files"] == []


def test_dirty_flag_is_true_when_a_tracked_file_changed(small_repo):
    from src.run_log import git_state

    (small_repo / "prices.csv").write_bytes(b"date,close\n2020-01-02,9.9\n")
    state = git_state(small_repo)
    assert state["git_dirty"] is True
    assert state["git_changed_files"] == ["M prices.csv"]


def test_dirty_flag_is_true_for_a_new_untracked_file(small_repo):
    """A new source file can change a result, so it counts."""
    from src.run_log import git_state

    (small_repo / "new_code.py").write_text("x = 1\n", encoding="utf-8")
    assert git_state(small_repo)["git_dirty"] is True


def test_outside_a_git_repo_the_state_is_unknown_not_clean(tmp_path):
    from src.run_log import git_state

    state = git_state(tmp_path)
    assert state["git_commit"] is None
    assert state["git_dirty"] is None


# --- the run log -------------------------------------------------------------

def _run(small_repo, **changes):
    from src.run_log import RunLog

    settings = dict(config=_config(), seed={"seed": 42},
                    input_files=[small_repo / "prices.csv"],
                    runs_dir=small_repo / "artifacts" / "runs",
                    repo_root=small_repo, command="main.py some-verb")
    settings.update(changes)
    return RunLog("some-verb", **settings)


def test_a_run_log_holds_every_field(small_repo):
    with _run(small_repo) as run:
        run.add_metrics(test_mae=np.float64(2.5), samples=np.int64(185),
                        by_day=np.array([1.0, 2.0]))
    log = json.loads(run.path.read_text(encoding="utf-8"))

    assert [field for field in REQUIRED_FIELDS if field not in log] == []
    assert log["verb"] == "some-verb"
    assert log["status"] == "finished"
    assert log["git_commit"] == _git(small_repo, "rev-parse", "HEAD")
    assert log["git_dirty"] is False
    assert log["seed"] == {"seed": 42}
    assert log["metrics"] == {"test_mae": 2.5, "samples": 185, "by_day": [1.0, 2.0]}
    assert log["runtime_seconds"] >= 0
    assert log["config"]["TICKER"] == "XYZ"
    assert log["config"]["SARIMA_ORDER"] == [1, 1, 1]
    assert log["environment"]["python"].startswith(
        f"{sys.version_info.major}.{sys.version_info.minor}")


def test_the_input_hash_is_the_files_sha256(small_repo):
    with _run(small_repo) as run:
        pass
    log = json.loads(run.path.read_text(encoding="utf-8"))
    expected = hashlib.sha256((small_repo / "prices.csv").read_bytes()).hexdigest()
    assert log["inputs"] == {
        "prices.csv": {"sha256": expected,
                       "bytes": (small_repo / "prices.csv").stat().st_size}}


def test_a_missing_input_file_is_an_error(small_repo):
    with pytest.raises(FileNotFoundError):
        _run(small_repo, input_files=[small_repo / "nope.csv"])


def test_writing_a_run_log_does_not_dirty_the_tree(small_repo):
    with _run(small_repo) as run:
        run.plot_path("plot.png").write_bytes(b"not really a png")
    assert run.path.exists()
    assert _git(small_repo, "status", "--porcelain") == ""


def test_the_log_sits_in_its_own_folder_and_lists_its_plots(small_repo):
    with _run(small_repo) as first:
        first.plot_path("backtest.png").write_bytes(b"x")
    with _run(small_repo) as second:
        pass
    assert first.folder != second.folder
    assert first.folder.parent == small_repo / "artifacts" / "runs"
    assert first.path == first.folder / "run.json"
    assert json.loads(first.path.read_text(encoding="utf-8"))["plots"] == ["backtest.png"]
    assert json.loads(second.path.read_text(encoding="utf-8"))["plots"] == []


def test_a_run_that_fails_is_logged_as_failed(small_repo):
    with pytest.raises(RuntimeError):
        with _run(small_repo) as run:
            run.add_metrics(reached=1)
            raise RuntimeError("boom")
    log = json.loads(run.path.read_text(encoding="utf-8"))
    assert log["status"] == "failed"
    assert "RuntimeError" in log["error"]
    assert log["metrics"] == {"reached": 1}


def test_this_repos_runs_folder_is_ignored_by_git():
    from src.config.paths import RUNS_DIR

    assert RUNS_DIR == REPO_ROOT / "artifacts" / "runs"
    done = subprocess.run(
        ["git", "check-ignore", "-q", "artifacts/runs/some-run/run.json"],
        cwd=REPO_ROOT)
    assert done.returncode == 0


# --- forecast dates (AUD-017) ------------------------------------------------

def test_forecast_dates_skip_weekends():
    from src.evaluation.visualization import next_weekdays

    # 2023-12-28 is a Thursday, the last day of the forecaster's data.
    days = next_weekdays(pd.Timestamp("2023-12-28"), 5)
    assert [str(d.date()) for d in days] == [
        "2023-12-29", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    assert all(d.dayofweek < 5 for d in days)


@pytest.mark.parametrize("last_day", pd.date_range("2023-12-25", "2023-12-31"))
def test_forecast_dates_are_weekdays_after_the_last_day_from_any_weekday(last_day):
    from src.evaluation.visualization import next_weekdays

    days = next_weekdays(last_day, 7)
    assert len(days) == 7
    assert all(d.dayofweek < 5 for d in days)
    assert days[0] > last_day
    assert list(days) == sorted(set(days))


# --- plots are saved ---------------------------------------------------------

class _FlatModel:
    """Stands in for the network: predicts the middle of the scaled range."""

    def predict(self, x, **_):
        return np.full((len(x), 5), 0.5)


def _forecaster_data():
    from src.data.loader import load_and_process_data

    cfg = load_config("regression")
    return cfg, load_and_process_data(
        cfg.PRICE_FILE, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE, split_leftover=cfg.SPLIT_LEFTOVER,
        price_repair=cfg.PRICE_REPAIR)


def test_the_forecast_plot_is_saved_and_its_dates_are_weekdays(tmp_path):
    from src.evaluation.visualization import plot_backtest_and_forecast

    cfg, data = _forecaster_data()
    out = tmp_path / "backtest_and_forecast.png"
    forecast = plot_backtest_and_forecast(_FlatModel(), data, cfg, save_path=out)

    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert out.stat().st_size > 10_000
    assert forecast["forecast_dates"] == [
        "2023-12-29", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    assert len(forecast["forecast_dollars"]) == cfg.LOOKUP_STEP


def test_the_ensemble_plot_is_saved_and_its_dates_are_weekdays(tmp_path):
    from src.evaluation.visualization import plot_backtest_and_forecast_ensemble

    class _Sarima:
        def get_forecast(self, steps):
            return SimpleNamespace(predicted_mean=np.zeros(steps))

    cfg, data = _forecaster_data()
    out = tmp_path / "ensemble.png"
    forecast = plot_backtest_and_forecast_ensemble(
        _FlatModel(), _Sarima(), data, cfg, save_path=out)

    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert all(pd.Timestamp(d).dayofweek < 5 for d in forecast["forecast_dates"])
    assert len(forecast["ensemble_forecast_dollars"]) == cfg.LOOKUP_STEP
    assert len(forecast["network_forecast_dollars"]) == cfg.LOOKUP_STEP


# --- every verb that produces a number writes a run log ----------------------

NUMBER_VERBS = {
    "analyze-sentiment": "step_2_analyze_sentiment",
    "train-models": "step_3_train_models",
    "regression-predict": "run_regression_predict",
    "regression-test": "run_regression_test",
    "regression-ensemble": "run_regression_ensemble",
}


@pytest.mark.parametrize("verb, handler", sorted(NUMBER_VERBS.items()))
def test_every_number_verbs_handler_opens_a_run_log(verb, handler):
    import main

    source = inspect.getsource(getattr(main, handler))
    assert f'RunLog("{verb}"' in source


def test_only_one_module_writes_run_logs():
    writers = [str(path.relative_to(REPO_ROOT)).replace("\\", "/")
               for path in [REPO_ROOT / "main.py", *(REPO_ROOT / "src").rglob("*.py")]
               if "run.json" in path.read_text(encoding="utf-8")]
    assert writers == ["src/run_log.py"]


def test_train_models_writes_a_complete_run_log(tmp_path):
    """The real verb, end to end, on the committed data."""
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    done = subprocess.run(
        [sys.executable, "main.py", "train-models", "--runs-dir", str(tmp_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr[-2000:]

    folders = list(tmp_path.iterdir())
    assert len(folders) == 1 and folders[0].name.endswith("_train-models")
    log = json.loads((folders[0] / "run.json").read_text(encoding="utf-8"))
    assert [field for field in REQUIRED_FIELDS if field not in log] == []
    assert log["status"] == "finished"
    assert log["git_commit"] == _git(REPO_ROOT, "rev-parse", "HEAD")
    assert isinstance(log["git_dirty"], bool)
    assert log["runtime_seconds"] > 0

    recorded = {
        line.split()[1].lstrip("*"): line.split()[0]
        for line in (REPO_ROOT / "data" / "raw" / "fnspid_prices.sha256")
        .read_text(encoding="utf-8").splitlines() if line.strip()}
    assert log["inputs"]["data/raw/fnspid/prices/KO.csv"]["sha256"] == (
        recorded["data/raw/fnspid/prices/KO.csv"])
    assert "data/processed/daily_sentiment_KO.csv" in log["inputs"]

    assert log["config"]["TICKER"] == "KO"
    assert log["config"]["PRICE_FILE"] == "data/raw/fnspid/prices/KO.csv"
    assert log["seed"]["interval_seed"] == 42
    assert log["metrics"]["test_days"] == 598
    for model in ("baseline", "enhanced"):
        assert 0 <= log["metrics"][model]["accuracy"] <= 1
    assert log["metrics"]["verdict"]
    assert f"Run log: {folders[0] / 'run.json'}" in done.stdout
