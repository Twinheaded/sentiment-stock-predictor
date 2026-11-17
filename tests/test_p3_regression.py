"""P3 (PHI-173) Phase B: the forecaster made measurable.

Written before the code. Four behaviours:

* dollar metrics from a known scaler and known predictions;
* the naive forecast on a hand-worked example;
* the same seed gives the same result;
* building the model raises no ``input_shape`` warning (AUD-022).

Everything here runs on made-up data. Nothing reads the IBM file or reaches
the network.
"""
import warnings

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.config.loader import load_config
from src.evaluation.regression_metrics import (
    dollar_metrics,
    last_known_close,
    naive_forecast,
    to_dollars,
)


def _scaler(low, high):
    """A MinMaxScaler that maps `low` dollars to 0 and `high` dollars to 1."""
    return MinMaxScaler().fit(np.array([[low], [high]], dtype="float64"))


# --- dollar metrics ---------------------------------------------------------

def test_to_dollars_undoes_the_scaler():
    scaler = _scaler(100.0, 200.0)
    scaled = np.array([[0.0, 0.5], [1.0, 0.25]])
    np.testing.assert_allclose(
        to_dollars(scaled, scaler), [[100.0, 150.0], [200.0, 125.0]])


def test_dollar_metrics_from_a_known_scaler_and_known_predictions():
    # Scale: 0 -> $100, 1 -> $200, so 0.01 scaled is $1.
    scaler = _scaler(100.0, 200.0)
    truth = to_dollars(np.array([[0.10, 0.20], [0.30, 0.40]]), scaler)
    predicted = to_dollars(np.array([[0.11, 0.18], [0.33, 0.44]]), scaler)
    # Errors in dollars: [[+1, -2], [+3, +4]].
    metrics = dollar_metrics(truth, predicted)

    assert metrics["mae"] == pytest.approx((1 + 2 + 3 + 4) / 4)        # 2.5
    assert metrics["rmse"] == pytest.approx(np.sqrt((1 + 4 + 9 + 16) / 4))
    assert metrics["mae_by_day"] == pytest.approx([(1 + 3) / 2, (2 + 4) / 2])
    assert metrics["rmse_by_day"] == pytest.approx(
        [np.sqrt((1 + 9) / 2), np.sqrt((4 + 16) / 2)])
    assert metrics["samples"] == 2
    assert metrics["forecast_days"] == 2


def test_dollar_metrics_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape"):
        dollar_metrics(np.zeros((3, 5)), np.zeros((3, 4)))


# --- the naive forecast -----------------------------------------------------

def test_naive_forecast_repeats_the_last_known_close():
    forecast = naive_forecast(np.array([100.0, 50.0]), forecast_days=3)
    np.testing.assert_array_equal(
        forecast, [[100.0, 100.0, 100.0], [50.0, 50.0, 50.0]])


def test_naive_forecast_scored_on_a_hand_worked_example():
    # Two samples, three forecast days.
    last_close = np.array([100.0, 50.0])
    truth = np.array([[101.0, 103.0, 99.0],
                      [50.0, 48.0, 53.0]])
    # Errors: [[-1, -3, +1], [0, +2, -3]] -> absolute [[1, 3, 1], [0, 2, 3]].
    metrics = dollar_metrics(truth, naive_forecast(last_close, 3))
    assert metrics["mae"] == pytest.approx(10 / 6)
    assert metrics["mae_by_day"] == pytest.approx([0.5, 2.5, 2.0])
    assert metrics["rmse"] == pytest.approx(np.sqrt((1 + 9 + 1 + 0 + 4 + 9) / 6))


def test_last_known_close_is_the_final_day_of_each_input_sequence():
    # 2 samples, 3 days, 2 features (Volume, Close). Close is column 1.
    scaler = _scaler(100.0, 200.0)
    sequences = np.array([
        [[9.0, 0.10], [9.0, 0.20], [9.0, 0.30]],
        [[9.0, 0.50], [9.0, 0.60], [9.0, 0.75]],
    ])
    np.testing.assert_allclose(
        last_known_close(sequences, ["Volume", "Close"], scaler),
        [130.0, 175.0])


# --- the seed ---------------------------------------------------------------

def test_the_seed_lives_in_the_regression_config():
    cfg = load_config("regression")
    assert type(cfg.SEED) is int


def _tiny_problem():
    rng = np.random.default_rng(0)
    return (rng.random((40, 6, 3)).astype("float32"),
            rng.random((40, 2)).astype("float32"),
            rng.random((10, 6, 3)).astype("float32"),
            rng.random((10, 2)).astype("float32"))


def _tiny_settings(seed):
    return dict(n_layers=1, layer_size=4, layer_type="GRU", dropout_rate=0.2,
                learning_rate=0.01, batch_size=8, epochs=3,
                early_stopping=True, patience=2, shuffle=False, seed=seed)


def test_the_same_seed_gives_the_same_result():
    from src.models.forecaster import train_forecaster

    x_train, y_train, x_val, y_val = _tiny_problem()
    runs = []
    for _ in range(2):
        model, record = train_forecaster(
            x_train, y_train, x_val, y_val, verbose=0, **_tiny_settings(7))
        runs.append((model.predict(x_val, verbose=0), record))

    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    assert runs[0][1]["val_loss"] == runs[1][1]["val_loss"]
    assert runs[0][1]["epochs_run"] == runs[1][1]["epochs_run"]


def test_a_different_seed_gives_a_different_result():
    """Guards the test above: it would pass trivially if nothing were random."""
    from src.models.forecaster import train_forecaster

    x_train, y_train, x_val, y_val = _tiny_problem()
    first, _ = train_forecaster(
        x_train, y_train, x_val, y_val, verbose=0, **_tiny_settings(7))
    second, _ = train_forecaster(
        x_train, y_train, x_val, y_val, verbose=0, **_tiny_settings(8))
    assert not np.array_equal(first.predict(x_val, verbose=0),
                              second.predict(x_val, verbose=0))


def test_training_record_names_the_epoch_it_stopped_at():
    from src.models.forecaster import train_forecaster

    x_train, y_train, x_val, y_val = _tiny_problem()
    _, record = train_forecaster(
        x_train, y_train, x_val, y_val, verbose=0, **_tiny_settings(7))
    assert 1 <= record["best_epoch"] <= record["epochs_run"] <= 3
    assert len(record["val_loss"]) == record["epochs_run"]


# --- AUD-022 ----------------------------------------------------------------

@pytest.mark.parametrize("layer_type", ["LSTM", "GRU", "RNN"])
def test_building_the_model_raises_no_input_shape_warning(layer_type):
    from src.models.regression import create_dl_model

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = create_dl_model(
            n_layers=2, layer_size=4, layer_type=layer_type,
            input_shape=(6, 3), output_sequence_length=2)

    offending = [str(w.message) for w in caught if "input_shape" in str(w.message)]
    assert offending == []
    assert model.input_shape == (None, 6, 3)
    assert model.output_shape == (None, 2)
