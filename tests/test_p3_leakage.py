"""P3 (PHI-173) Phase C: the leaks fixed.

Written before the code. Three groups:

* the one chronological splitter both pipelines use (sizes, order, the gap,
  the leftover sample, tiny inputs);
* the perturbation test: changing prices in the test period changes nothing
  in the scalers, the training data or the validation data;
* no sample in an earlier part shares a target day with a later part.

The synthetic tests read no file. Two tests use real data (KO's FNSPID slice
and the cached IBM file) and are skipped where those files are absent.
"""
import inspect
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.config.loader import load_config
from src.config.paths import REPO_ROOT, SEQUENCE_CACHE_DIR
from src.data.splitting import chronological_split

FEATURES = ["Open", "High", "Low", "Close", "Volume",
            "Return", "SMA_10", "EMA_20", "RSI_14"]


# --- the splitter -----------------------------------------------------------

def test_classification_gets_exactly_todays_split():
    # KO: 2,991 modelled rows. The leftover sample goes to training.
    train, val, test = chronological_split(
        2991, test_size=0.2, validation_size=0.1, gap=0, leftover="train")
    assert (len(train), len(val), len(test)) == (2154, 239, 598)
    assert (train.start, val.start, test.start, test.stop) == (0, 2154, 2393, 2991)


def test_forecaster_keeps_its_185_test_samples():
    # IBM: 923 samples. The leftover sample goes to test, as it always has.
    train, val, test = chronological_split(
        923, test_size=0.2, validation_size=0.1, gap=4, leftover="test")
    assert test == range(738, 923) and len(test) == 185
    # Of the other 738: 73 validation, 665 training, each giving up its last 4.
    assert train == range(0, 661)
    assert val == range(665, 734)


def test_the_two_leftover_rules_differ_by_one_sample():
    by_train = chronological_split(
        923, test_size=0.2, validation_size=0.1, gap=0, leftover="train")
    by_test = chronological_split(
        923, test_size=0.2, validation_size=0.1, gap=0, leftover="test")
    assert len(by_train[2]) == 184
    assert len(by_test[2]) == 185


def test_leftover_has_no_default():
    with pytest.raises(TypeError):
        chronological_split(100, test_size=0.2, validation_size=0.1, gap=0)
    with pytest.raises(ValueError, match="leftover"):
        chronological_split(
            100, test_size=0.2, validation_size=0.1, gap=0, leftover="middle")


@pytest.mark.parametrize("n", [10, 57, 100, 923, 2991])
@pytest.mark.parametrize("gap", [0, 1, 4])
@pytest.mark.parametrize("leftover", ["train", "test"])
def test_parts_are_in_order_and_the_gap_is_given_up_by_the_earlier_part(
        n, gap, leftover):
    try:
        train, val, test = chronological_split(
            n, test_size=0.2, validation_size=0.1, gap=gap, leftover=leftover)
    except ValueError:
        # Too few samples for this gap: covered by the tiny-input test.
        assert n <= 57
        return
    no_gap = chronological_split(
        n, test_size=0.2, validation_size=0.1, gap=0, leftover=leftover)

    assert train.start == 0 and test.stop == n
    assert train.stop <= val.start and val.stop <= test.start
    # Each later part starts where it would without a gap.
    assert val.start == no_gap[1].start and test.start == no_gap[2].start
    assert test == no_gap[2]
    # The earlier part of each boundary is `gap` samples shorter.
    assert val.start - train.stop == gap
    assert test.start - val.stop == gap


def test_without_a_validation_set_training_gives_up_the_gap_before_test():
    train, val, test = chronological_split(
        100, test_size=0.2, validation_size=0.0, gap=4, leftover="train")
    assert len(val) == 0
    assert test == range(80, 100)
    assert train == range(0, 76)


@pytest.mark.parametrize("n", [0, 1, 4])
def test_tiny_inputs_are_refused_with_a_clear_error(n):
    with pytest.raises(ValueError, match="too few samples"):
        chronological_split(
            n, test_size=0.2, validation_size=0.1, gap=0, leftover="train")


def test_a_gap_that_empties_a_part_is_refused():
    # 20 samples -> 15 / 1 / 4 before the gap; a gap of 4 empties validation.
    with pytest.raises(ValueError, match="too few samples"):
        chronological_split(
            20, test_size=0.2, validation_size=0.1, gap=4, leftover="train")


@pytest.mark.parametrize("bad", [
    dict(test_size=0.0), dict(test_size=1.0), dict(validation_size=-0.1),
    dict(validation_size=1.0), dict(gap=-1)])
def test_bad_fractions_and_gaps_are_refused(bad):
    kwargs = dict(test_size=0.2, validation_size=0.1, gap=0, leftover="train")
    kwargs.update(bad)
    with pytest.raises(ValueError):
        chronological_split(100, **kwargs)


# --- both pipelines pass the leftover rule explicitly -------------------------

def test_each_pipeline_names_its_leftover_rule_in_the_config():
    assert load_config("classification").SPLIT_LEFTOVER == "train"
    assert load_config("regression").SPLIT_LEFTOVER == "test"
    assert type(load_config("regression").VALIDATION_SIZE) is float


def test_neither_pipeline_has_a_default_for_the_leftover_rule():
    from src.data.loader import build_forecaster_data
    from src.features.engineering import StockFeatureEngineer

    for function in (build_forecaster_data,
                     StockFeatureEngineer.prepare_modeling_data):
        parameter = inspect.signature(function).parameters["split_leftover"]
        assert parameter.default is inspect.Parameter.empty, function.__name__


def test_the_random_split_option_is_gone():
    from src.data.loader import build_forecaster_data, load_and_process_data

    cfg = load_config("regression")
    assert not hasattr(cfg, "SHUFFLE")
    assert not hasattr(cfg, "SPLIT_BY_DATE")
    for function in (build_forecaster_data, load_and_process_data):
        names = set(inspect.signature(function).parameters)
        assert not names & {"shuffle", "split_by_date"}, function.__name__


def test_training_takes_no_test_data():
    """One function trains, and it is given training and validation data only."""
    from src.models.forecaster import train_forecaster

    names = set(inspect.signature(train_forecaster).parameters)
    assert {"x_train", "y_train", "x_val", "y_val"} <= names
    assert not [name for name in names if "test" in name]


# --- the forecaster's data on made-up prices --------------------------------

N_STEPS, LOOKUP = 10, 3


def _prices(n_rows=320, seed=0):
    """A made-up price history that drifts upward, so the test period holds
    the highest prices (as IBM's does)."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0.15, 1.0, n_rows))
    frame = pd.DataFrame({
        "Open": close + rng.normal(0, 0.3, n_rows),
        "High": close + 1.0,
        "Low": close - 1.0,
        "Close": close,
        "Volume": rng.integers(1_000, 5_000, n_rows).astype("float64"),
    }, index=pd.bdate_range("2020-01-01", periods=n_rows, name="Date"))
    return frame


def _build(frame):
    from src.data.loader import build_forecaster_data

    return build_forecaster_data(
        frame, n_steps=N_STEPS, feature_columns=FEATURES, lookup_step=LOOKUP,
        test_size=0.2, validation_size=0.1, split_leftover="test")


def _scaler_numbers(data):
    return {column: (scaler.data_min_.copy(), scaler.data_max_.copy())
            for column, scaler in data["scalers"].items()}


def test_parts_have_the_splitters_sizes_and_the_gap_is_forecast_days_minus_one():
    data = _build(_prices())
    samples = len(data["sample_target_dates"])
    train, val, test = chronological_split(
        samples, test_size=0.2, validation_size=0.1, gap=LOOKUP - 1,
        leftover="test")
    assert data["gap"] == LOOKUP - 1
    assert (len(data["X_train"]), len(data["X_val"]), len(data["X_test"])) == (
        len(train), len(val), len(test))
    assert data["split"] == {"train": (train.start, train.stop),
                             "validation": (val.start, val.stop),
                             "test": (test.start, test.stop)}
    assert data["X_train"].shape[1:] == (N_STEPS, len(FEATURES))
    assert data["y_val"].shape[1] == LOOKUP
    assert len(data["test_dates"]) == len(data["X_test"])


def test_changing_test_period_prices_changes_nothing_before_it():
    """The acceptance test for the leak fix."""
    frame = _prices()
    before = _build(frame)

    # The test period: every day from the first test target day on.
    first_test_target_day = pd.Timestamp(before["sample_target_dates"][
        before["split"]["test"][0], 0])
    changed = frame.copy()
    in_test_period = changed.index >= first_test_target_day
    assert in_test_period.sum() > 20
    changed.loc[in_test_period, ["Open", "High", "Low", "Close"]] *= 3.0
    changed.loc[in_test_period, "Volume"] *= 7.0
    after = _build(changed)

    for column, (low, high) in _scaler_numbers(before).items():
        np.testing.assert_array_equal(low, after["scalers"][column].data_min_)
        np.testing.assert_array_equal(high, after["scalers"][column].data_max_)
    for key in ("X_train", "y_train", "X_val", "y_val"):
        np.testing.assert_array_equal(before[key], after[key])
    # And the change did reach the test data, so the test above means something.
    assert not np.array_equal(before["y_test"], after["y_test"])


def test_scalers_are_fit_on_training_rows_only():
    frame = _prices()
    data = _build(frame)
    last_training_target_day = pd.Timestamp(
        data["sample_target_dates"][data["split"]["train"][1] - 1, -1])
    first_used_day = pd.Timestamp(data["first_row_date"])
    training_rows = frame.loc[first_used_day:last_training_target_day]

    close_scaler = data["scalers"]["Close"]
    assert close_scaler.data_max_[0] == pytest.approx(training_rows["Close"].max())
    assert close_scaler.data_min_[0] == pytest.approx(training_rows["Close"].min())
    assert data["scaler_fit_rows"] == len(training_rows)
    # The whole series reaches higher than the training rows do.
    assert frame["Close"].max() > close_scaler.data_max_[0]
    # So scaled test targets go above 1: the scaler never saw them.
    assert data["y_test"].max() > 1.0


def test_no_earlier_part_shares_a_target_day_with_a_later_part():
    data = _build(_prices())
    targets = data["sample_target_dates"]

    def days(part):
        start, stop = data["split"][part]
        return set(targets[start:stop].ravel())

    assert not days("train") & days("validation")
    assert not days("validation") & days("test")
    assert not days("train") & days("test")
    assert max(days("train")) < min(days("validation"))
    assert max(days("validation")) < min(days("test"))


def test_without_the_gap_neighbouring_parts_would_share_target_days():
    """Guards the test above: the gap is what makes it pass."""
    data = _build(_prices())
    targets = data["sample_target_dates"]
    samples = len(targets)
    train, val, _ = chronological_split(
        samples, test_size=0.2, validation_size=0.1, gap=0, leftover="test")
    assert set(targets[train.start:train.stop].ravel()) & set(
        targets[val.start:val.stop].ravel())


# --- real data --------------------------------------------------------------

def test_ko_still_splits_2154_239_598():
    from src.models.experiment import prepare_data

    cfg = load_config("classification")
    if not (os.path.exists(cfg.PRICE_FILE)
            and os.path.exists(cfg.DAILY_SENTIMENT_FILE)):
        pytest.skip("KO's FNSPID slice is not on this machine")
    _, data = prepare_data(cfg)
    assert (len(data["X_train"]), len(data["X_val"]), len(data["X_test"])) == (
        2154, 239, 598)


def test_ibms_test_set_is_the_185_samples_phase_b_scored():
    from src.data.loader import load_and_process_data
    from src.evaluation.regression_metrics import to_dollars

    cfg = load_config("regression")
    cache = os.path.join(
        SEQUENCE_CACHE_DIR, f"{cfg.TICKER}_{cfg.START_DATE}_{cfg.END_DATE}.csv")
    if not os.path.exists(cache):
        pytest.skip("the cached IBM price file is not on this machine")
    as_found = json.loads(
        (REPO_ROOT / "docs" / "analysis" / "p3-regression-as-found.json")
        .read_text(encoding="utf-8"))["data"]

    data = load_and_process_data(
        cfg.TICKER, cfg.START_DATE, cfg.END_DATE,
        n_steps=cfg.N_STEPS, feature_columns=cfg.FEATURE_COLUMNS,
        lookup_step=cfg.LOOKUP_STEP, test_size=cfg.TEST_SIZE,
        validation_size=cfg.VALIDATION_SIZE,
        split_leftover=cfg.SPLIT_LEFTOVER)

    assert (len(data["X_train"]), len(data["X_val"]), len(data["X_test"])) == (
        661, 69, 185)
    first_target_days = [str(np.datetime64(d, "D")) for d in data["test_dates"]]
    assert first_target_days == as_found["test_sample_first_target_days"]
    assert first_target_days[0] == "2023-03-31"
    assert first_target_days[-1] == "2023-12-22"
    last_target_day = str(np.datetime64(data["sample_target_dates"][-1, -1], "D"))
    assert last_target_day == "2023-12-29"
    # The same targets in dollars, whichever scaler they went through.
    np.testing.assert_allclose(
        to_dollars(data["y_test"], data["scalers"]["Close"]),
        np.array(as_found["test_targets_dollars"]), atol=1e-3)
