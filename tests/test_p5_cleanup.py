"""P5 (PHI-175) Phase A: the clean-up before the README is written.

Written before the code.

* The Alpha Vantage collector, its verb, its key, its files and the tool that
  read them are gone, and no code left in the repo names them.
* ``run-all`` keeps its two steps and its help says what it needs.
* The forecast line in both plots starts on the last day of data, at that
  day's close (it used to start a week early, on the last test sample's
  first target day).
* ``requirements.txt`` no longer pins the packages nothing imports.
"""
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.config.loader import load_config  # noqa: E402
from src.config.paths import REPO_ROOT  # noqa: E402

THIS_FILE = Path(__file__).resolve()

REMOVED_FILES = [
    "src/sentiment/collector.py",
    "tests/test_sentiment_collector.py",
    "tools/analyse_sentiment_change.py",
    "data/raw/sentiment_cache/daily_sentiment_IBM_2023-01-01_2023-12-31.csv",
    "data/raw/sentiment_cache/daily_sentiment_IBM_2024-01-01_2024-12-31.csv",
    "data/raw/sentiment_cache/daily_sentiment_KO_2018-01-01_2023-12-31.csv",
    "data/raw/sentiment_cache/daily_sentiment_KO_2023-01-01_2024-12-31.csv",
    ".env.example",
]

# Names only the removed code used. No code or config left may hold them.
REMOVED_NAMES = [
    "collector",
    "collect-news",
    "collect_news",
    "check_api_keys",
    "ALPHA_VANTAGE",
    "dotenv",
    "NEWS_CACHE_DIR",
    "RAW_NEWS_FILE",
    "STOCK_CACHE_DIR",
    "sentiment_cache",
    "analyse_sentiment_change",
]

REMOVED_PACKAGES = [
    "imbalanced-learn",
    "sklearn-compat",
    "mplfinance",
    "seaborn",
    "python-dotenv",
]


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True,
                          capture_output=True, text=True).stdout


def _code_files():
    """Every tracked Python and YAML file that is still on disk.

    The two P5 test files are left out: they name the removed things only
    to check that they are absent.
    """
    names = _git("ls-files", "*.py", "*.yaml", "*.yml").splitlines()
    paths = [REPO_ROOT / name for name in names]
    return [path for path in paths
            if path.exists() and path.resolve() != THIS_FILE
            and not path.name.startswith("test_p5_")]


def _main(*args):
    return subprocess.run([sys.executable, "main.py", *args], cwd=REPO_ROOT,
                          capture_output=True, text=True, encoding="utf-8",
                          timeout=300)


# --- the collector and what it owned are gone --------------------------------

@pytest.mark.parametrize("name", REMOVED_FILES)
def test_the_removed_file_is_gone(name):
    assert not (REPO_ROOT / name).exists()
    assert _git("ls-files", "--", name).strip() == ""


@pytest.mark.parametrize("name", REMOVED_NAMES)
def test_no_code_or_config_names_what_was_removed(name):
    files = _code_files()
    assert len(files) > 30          # the search really looked at the repo
    holders = [str(path.relative_to(REPO_ROOT)) for path in files
               if name.lower() in path.read_text(encoding="utf-8").lower()]
    assert holders == []


def test_nothing_imports_the_collector():
    pattern = re.compile(r"^\s*(from|import)\s+[\w.]*collector", re.MULTILINE)
    holders = [str(path.relative_to(REPO_ROOT)) for path in _code_files()
               if pattern.search(path.read_text(encoding="utf-8"))]
    assert holders == []


def test_env_files_are_still_ignored():
    done = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=REPO_ROOT)
    assert done.returncode == 0


def test_the_old_news_folder_is_ignored_whole():
    """Raw third-party articles may still sit there on the original laptop."""
    for name in ("raw_news_IBM_2023-01-01_2023-12-31.csv",
                 "daily_sentiment_IBM_2023-01-01_2023-12-31.csv"):
        done = subprocess.run(
            ["git", "check-ignore", "-q", f"data/raw/sentiment_cache/{name}"],
            cwd=REPO_ROOT)
        assert done.returncode == 0


def test_the_config_holds_no_collector_path():
    cfg = load_config("classification")
    assert not hasattr(cfg, "NEWS_CACHE_DIR")
    assert not hasattr(cfg, "RAW_NEWS_FILE")


# --- main.py -----------------------------------------------------------------

def test_main_has_no_collect_news_verb():
    help_text = _main("--help")
    assert help_text.returncode == 0
    assert "collect-news" not in help_text.stdout

    refused = _main("collect-news")
    assert refused.returncode == 2
    assert "invalid choice" in refused.stderr


def test_main_has_no_key_check_and_no_collect_step():
    import main

    assert not hasattr(main, "check_api_keys")
    assert not hasattr(main, "step_1_collect_news")
    assert not hasattr(main, "load_dotenv")


def test_run_all_help_says_what_a_clone_lacks():
    help_text = " ".join(_main("--help").stdout.split())
    # The last mention is the verb's own entry; the first is the list of verbs.
    start = help_text.rindex("run-all")
    about_run_all = help_text[start:start + 400]
    assert "analyze-sentiment" in about_run_all
    assert "train-models" in about_run_all
    assert "data/raw/fnspid/news" in about_run_all
    assert "not in a clone" in about_run_all


def test_run_all_still_runs_its_two_steps():
    import inspect

    source = Path(inspect.getsourcefile(__import__("main"))).read_text(
        encoding="utf-8")
    block = source[source.index('args.action == "run-all"'):]
    block = block[:block.index("elif")]
    assert "step_2_analyze_sentiment()" in block
    assert "step_3_train_models()" in block


# --- the forecast line -------------------------------------------------------

class _FlatModel:
    """Stands in for the network: predicts the middle of the scaled range."""

    def predict(self, x, **_):
        return np.full((len(x), 5), 0.5)


class _Sarima:
    def get_forecast(self, steps):
        return SimpleNamespace(predicted_mean=np.zeros(steps))


@pytest.fixture(scope="module")
def forecaster():
    from src.data.loader import load_and_process_data

    cfg = load_config("regression")
    data = load_and_process_data(
        cfg.PRICE_FILE, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE, split_leftover=cfg.SPLIT_LEFTOVER,
        price_repair=cfg.PRICE_REPAIR)
    return cfg, data


@pytest.fixture
def keep_figure(monkeypatch):
    """Stop the plot functions closing their figure, so it can be read."""
    from src.evaluation import visualization

    monkeypatch.setattr(visualization, "_save_and_show", lambda save_path: None)
    yield
    plt.close("all")


def _lines_labelled(*starts):
    lines = [line for line in plt.gca().get_lines()
             if str(line.get_label()).startswith(starts)]
    assert lines, [line.get_label() for line in plt.gca().get_lines()]
    return lines


def _first_point(line):
    """The line's first point as (date, value)."""
    x = line.get_xdata()[0]
    if isinstance(x, (int, float, np.integer, np.floating)):
        x = mdates.num2date(x).replace(tzinfo=None)
    return pd.Timestamp(x).normalize(), float(line.get_ydata()[0])


def _assert_starts_on_the_last_day(line, data):
    last_day = pd.Timestamp(data["df"].index[-1]).normalize()
    last_close = float(data["df"]["Close"].iloc[-1])
    # The committed IBM file ends on Thursday 2023-12-28.
    assert str(last_day.date()) == "2023-12-28"

    day, value = _first_point(line)
    assert day == last_day
    assert value == pytest.approx(last_close, abs=1e-9)
    # Six points: the last day of data, then the five forecast days.
    assert len(line.get_xdata()) == 6
    second = line.get_xdata()[1]
    if isinstance(second, (int, float, np.integer, np.floating)):
        second = mdates.num2date(second).replace(tzinfo=None)
    assert str(pd.Timestamp(second).date()) == "2023-12-29"


def test_the_forecast_line_starts_on_the_last_day_of_data(forecaster, keep_figure):
    from src.evaluation.visualization import plot_backtest_and_forecast

    cfg, data = forecaster
    plot_backtest_and_forecast(_FlatModel(), data, cfg)

    (line,) = _lines_labelled("Forecasted Price")
    _assert_starts_on_the_last_day(line, data)


def test_the_ensemble_forecast_lines_start_on_the_last_day_of_data(
        forecaster, keep_figure):
    from src.evaluation.visualization import plot_backtest_and_forecast_ensemble

    cfg, data = forecaster
    plot_backtest_and_forecast_ensemble(_FlatModel(), _Sarima(), data, cfg)

    lines = _lines_labelled("Ensemble Forecast", "DL Only Forecast")
    assert len(lines) == 2
    for line in lines:
        _assert_starts_on_the_last_day(line, data)


# --- requirements.txt --------------------------------------------------------

@pytest.mark.parametrize("package", REMOVED_PACKAGES)
def test_requirements_no_longer_pin_the_package(package):
    lines = (REPO_ROOT / "requirements.txt").read_text(
        encoding="utf-8").splitlines()
    names = [line.split("==")[0].strip().lower().replace("_", "-")
             for line in lines if line.strip()]
    assert package not in names


def test_requirements_keep_what_the_rebuild_tool_needs():
    text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "\nrequests==" in "\n" + text
