"""P4 (PHI-174) Phase B: the forecaster on the committed IBM file.

Written before the code.

* The seam repair (Phil's decision of 25 Nov 2026): on a small made-up
  table; on the real file, where the 2020-04-02 return becomes about +4.6%;
  and refused for a file whose SHA-256 isn't the one in the config.
* The forecaster's data comes from the committed file, through the
  project's one price reader.
* No code path downloads prices.
* The split is 185 test samples by the forecaster's rule.
"""
import hashlib
import inspect
import re

import numpy as np
import pandas as pd
import pytest

from src.config.loader import load_config
from src.config.paths import FNSPID_PRICES_DIR, REPO_ROOT

IBM_FILE = FNSPID_PRICES_DIR / "IBM.csv"
RECORDED = {
    line.split()[1].lstrip("*"): line.split()[0]
    for line in (REPO_ROOT / "data" / "raw" / "fnspid_prices.sha256")
    .read_text(encoding="utf-8").splitlines() if line.strip()}
IBM_SHA256 = RECORDED["data/raw/fnspid/prices/IBM.csv"]


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the repair on a made-up table ------------------------------------------

MADE_UP = (
    "date,open,high,low,close,adj close,volume\n"   # newest first, as FNSPID
    "2020-01-08,100.0,102.0,99.0,101.0,90.0,2000\n"
    "2020-01-07,100.0,102.0,99.0,101.0,90.0,2000\n"
    "2020-01-06,110.0,112.2,108.9,111.1,95.0,1000\n"
    "2020-01-03,110.0,112.2,108.9,111.1,95.0,1000\n"
)


def _made_up_file(tmp_path):
    path = tmp_path / "MADE_UP.csv"
    path.write_bytes(MADE_UP.encode("ascii"))
    return path


def _repair_for(path, **changes):
    repair = {
        "file_sha256": _sha256(path),
        "before_date": "2020-01-07",
        "factor": 1.1,
        "divide": ["Open", "High", "Low", "Close"],
        "multiply": ["Volume"],
    }
    repair.update(changes)
    return repair


def test_repair_rescales_only_the_rows_before_the_date(tmp_path):
    from src.data.prices import load_fnspid_prices, repair_price_seam

    path = _made_up_file(tmp_path)
    raw = load_fnspid_prices(path)
    repaired = repair_price_seam(raw, path, _repair_for(path))

    before = repaired[repaired["Date"] < "2020-01-07"]
    after = repaired[repaired["Date"] >= "2020-01-07"]
    assert len(before) == 2 and len(after) == 2
    # 110 / 1.1 = 100, and so on: the early rows land on the later scale.
    np.testing.assert_allclose(before["Open"], 100.0)
    np.testing.assert_allclose(before["High"], 102.0)
    np.testing.assert_allclose(before["Low"], 99.0)
    np.testing.assert_allclose(before["Close"], 101.0)
    np.testing.assert_allclose(before["Volume"], 1100.0)
    # Rows on and after the date are untouched.
    pd.testing.assert_frame_equal(
        after.reset_index(drop=True),
        raw[raw["Date"] >= "2020-01-07"].reset_index(drop=True))
    # The seam is gone: no step across the join.
    assert repaired["Close"].pct_change().abs().max() == pytest.approx(0.0, abs=1e-12)


def test_repair_changes_neither_its_input_table_nor_the_file(tmp_path):
    from src.data.prices import load_fnspid_prices, repair_price_seam

    path = _made_up_file(tmp_path)
    digest = _sha256(path)
    raw = load_fnspid_prices(path)
    untouched = raw.copy()
    repair_price_seam(raw, path, _repair_for(path))
    pd.testing.assert_frame_equal(raw, untouched)
    assert _sha256(path) == digest


def test_no_repair_configured_means_no_change(tmp_path):
    from src.data.prices import load_fnspid_prices, repair_price_seam

    path = _made_up_file(tmp_path)
    raw = load_fnspid_prices(path)
    pd.testing.assert_frame_equal(repair_price_seam(raw, path, None), raw)


def test_a_file_with_a_different_hash_is_refused(tmp_path):
    """So a corrected file can never be repaired twice."""
    from src.data.prices import load_fnspid_prices, repair_price_seam

    path = _made_up_file(tmp_path)
    repair = _repair_for(path)
    path.write_bytes(MADE_UP.replace("111.1", "111.2").encode("ascii"))
    with pytest.raises(ValueError, match="refus"):
        repair_price_seam(load_fnspid_prices(path), path, repair)


@pytest.mark.parametrize("bad", [
    dict(factor=0), dict(factor=-1.046), dict(divide=["Nope"]),
    dict(multiply=["Close"])])   # Close can't be both divided and multiplied
def test_a_malformed_repair_is_refused(tmp_path, bad):
    from src.data.prices import load_fnspid_prices, repair_price_seam

    path = _made_up_file(tmp_path)
    with pytest.raises(ValueError):
        repair_price_seam(load_fnspid_prices(path), path, _repair_for(path, **bad))


# --- the repair in the config, on the real file -----------------------------

def test_the_repair_lives_in_the_config():
    repair = load_config("regression").PRICE_REPAIR
    assert repair["file_sha256"] == IBM_SHA256
    assert repair["before_date"] == "2020-04-02"
    assert repair["factor"] == 1.046
    assert repair["divide"] == ["Open", "High", "Low", "Close"]
    assert repair["multiply"] == ["Volume"]


def test_on_the_real_file_the_hidden_move_comes_back():
    from src.data.prices import load_fnspid_prices, repair_price_seam

    cfg = load_config("regression")
    raw = load_fnspid_prices(IBM_FILE).set_index("Date")
    repaired = repair_price_seam(
        load_fnspid_prices(IBM_FILE), IBM_FILE, cfg.PRICE_REPAIR).set_index("Date")

    day, previous = pd.Timestamp("2020-04-02"), pd.Timestamp("2020-04-01")
    raw_return = raw.loc[day, "Close"] / raw.loc[previous, "Close"] - 1
    repaired_return = repaired.loc[day, "Close"] / repaired.loc[previous, "Close"] - 1
    assert raw_return == pytest.approx(0.0002, abs=0.0005)       # the seam hid it
    assert repaired_return == pytest.approx(0.046, abs=0.001)    # about +4.6%

    # Exactly the rows before the seam moved, by exactly the factor.
    early = raw.index < day
    for column in ("Open", "High", "Low", "Close"):
        np.testing.assert_allclose(
            repaired.loc[early, column], raw.loc[early, column] / 1.046)
        np.testing.assert_array_equal(
            repaired.loc[~early, column], raw.loc[~early, column])
    np.testing.assert_allclose(
        repaired.loc[early, "Volume"], raw.loc[early, "Volume"] * 1.046)
    np.testing.assert_array_equal(
        repaired.loc[~early, "Volume"], raw.loc[~early, "Volume"])
    # 63 of them fall in the forecaster's window.
    window = (raw.index >= "2020-01-02") & early
    assert int(window.sum()) == 63


def test_the_committed_file_is_not_changed_by_reading_it():
    from src.data.loader import load_and_process_data

    cfg = load_config("regression")
    load_and_process_data(
        cfg.PRICE_FILE, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE, split_leftover=cfg.SPLIT_LEFTOVER,
        price_repair=cfg.PRICE_REPAIR)
    assert _sha256(IBM_FILE) == IBM_SHA256


# --- the forecaster's data comes from the committed file --------------------

def _forecaster_data():
    from src.data.loader import load_and_process_data

    cfg = load_config("regression")
    return cfg, load_and_process_data(
        cfg.PRICE_FILE, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE, split_leftover=cfg.SPLIT_LEFTOVER,
        price_repair=cfg.PRICE_REPAIR)


def test_the_config_points_the_forecaster_at_the_committed_file():
    cfg = load_config("regression")
    assert str(cfg.PRICE_FILE).replace("\\", "/").endswith(
        "data/raw/fnspid/prices/IBM.csv")
    assert _sha256(IBM_FILE) == IBM_SHA256


def test_the_forecasters_rows_are_the_committed_files_rows():
    from src.data.prices import load_fnspid_prices

    _, data = _forecaster_data()
    frame = data["df"]
    assert len(frame) == 1005
    assert str(frame.index[0].date()) == "2020-01-02"
    assert str(frame.index[-1].date()) == "2023-12-28"

    raw = load_fnspid_prices(IBM_FILE).set_index("Date").loc[frame.index]
    late = frame.index >= "2020-04-02"
    np.testing.assert_array_equal(frame.loc[late, "Close"], raw.loc[late, "Close"])
    np.testing.assert_allclose(
        frame.loc[~late, "Close"], raw.loc[~late, "Close"] / 1.046)
    assert int((~late).sum()) == 63


def test_the_split_is_185_test_samples_by_the_forecasters_rule():
    cfg, data = _forecaster_data()
    assert cfg.SPLIT_LEFTOVER == "test"
    assert len(data["X_test"]) == 185
    # 1,005 rows -> 986 after the indicators' warm-up -> 922 samples.
    assert len(data["sample_target_dates"]) == 922
    assert (len(data["X_train"]), len(data["X_val"]), len(data["X_test"])) == (
        660, 69, 185)
    last_target_day = str(np.datetime64(data["sample_target_dates"][-1, -1], "D"))
    assert last_target_day == "2023-12-28"


def test_the_test_window_does_not_touch_the_repaired_rows():
    _, data = _forecaster_data()
    first_test_input_day = data["df"].index[-data["rows_used"]:][data["split"]["test"][0]]
    assert first_test_input_day > pd.Timestamp("2020-04-02")


# --- nothing downloads ------------------------------------------------------

CODE_FILES = sorted(
    [REPO_ROOT / "main.py"]
    + [p for p in (REPO_ROOT / "src").rglob("*.py")]
    + [p for p in (REPO_ROOT / "tools").glob("p[34]_*.py")])


def test_no_code_imports_the_price_download_library():
    offenders = [str(path.relative_to(REPO_ROOT)) for path in CODE_FILES
                 if re.search(r"^\s*(import|from)\s+yfinance\b",
                              path.read_text(encoding="utf-8"), re.M)]
    assert offenders == []


def test_the_loader_has_no_download_path_and_no_cache_folder():
    import src.data.loader as loader

    source = inspect.getsource(loader)
    assert "download" not in source.lower()
    assert "data_cache" not in source and "SEQUENCE_CACHE_DIR" not in source
    assert not hasattr(loader, "yf")


def test_a_missing_price_file_is_an_error_not_a_download(tmp_path):
    from src.data.loader import load_and_process_data

    cfg = load_config("regression")
    with pytest.raises(FileNotFoundError):
        load_and_process_data(
            tmp_path / "NOPE.csv", cfg.START_DATE, cfg.END_DATE,
            n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
            lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
            validation_size=cfg.VALIDATION_SIZE,
            split_leftover=cfg.SPLIT_LEFTOVER, price_repair=None)


def test_both_pipelines_use_the_one_price_reader():
    import src.data.loader as loader
    import src.features.engineering as engineering
    import src.sentiment.scoring as scoring
    from src.data.prices import load_fnspid_prices

    assert engineering.load_fnspid_prices is load_fnspid_prices
    assert scoring.load_fnspid_prices is load_fnspid_prices
    assert loader.load_fnspid_prices is load_fnspid_prices


# --- the as-found check's rule: "one unit in the last place", per cell -------

def test_neighbouring_floats_pass_and_anything_further_fails():
    """Phil's decision of 25 Nov 2026: a cell may differ from today's value
    only by landing on the neighbouring floating-point number."""
    from tools.p4_as_found import _are_neighbours

    value = np.array([100.51625239005736, 1477100.0, 0.001])
    one_step = np.nextafter(value, np.inf)
    two_steps = np.nextafter(one_step, np.inf)
    assert _are_neighbours(value, value).all()
    assert _are_neighbours(value, one_step).all()
    assert _are_neighbours(one_step, value).all()
    assert not _are_neighbours(value, two_steps).any()
    # Measured per cell, not against one fixed number: a difference that is
    # one step for a large value is many steps for a small one.
    step_of_large = one_step[1] - value[1]
    assert not _are_neighbours(value[2:], value[2:] + step_of_large).any()
