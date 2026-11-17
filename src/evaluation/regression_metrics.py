"""Dollar-scale metrics for the price forecaster, and the naive forecast.

The forecaster trains on prices squeezed into 0..1 by a scaler, so the errors
Keras prints are in scaled units that mean nothing to a reader. Everything
here works in dollars.

No TensorFlow import: these are plain NumPy and are cheap to test.

Definitions (P3, PHI-173):

* ``truth`` and ``predicted`` are arrays of shape (samples, forecast days),
  in dollars.
* MAE is the mean absolute error over every sample and every forecast day.
* RMSE is the square root of the mean squared error over the same cells.
* ``*_by_day`` gives the same two numbers for each forecast day on its own.
* The naive forecast says each of the next days equals the last known close:
  the close on the final day of the sample's input sequence.
"""
import numpy as np


def to_dollars(scaled, close_scaler):
    """Turn scaled close prices back into dollars, keeping the array's shape."""
    scaled = np.asarray(scaled, dtype="float64")
    flat = close_scaler.inverse_transform(scaled.reshape(-1, 1))
    return flat.reshape(scaled.shape)


def last_known_close(sequences, feature_columns, close_scaler):
    """The close, in dollars, on the final day of each input sequence.

    ``sequences`` has shape (samples, days, features), scaled, with features
    in the order of ``feature_columns``.
    """
    close_index = list(feature_columns).index("Close")
    return to_dollars(np.asarray(sequences)[:, -1, close_index], close_scaler)


def naive_forecast(last_close, forecast_days):
    """Each of the next ``forecast_days`` days equals the last known close."""
    last_close = np.asarray(last_close, dtype="float64")
    return np.repeat(last_close[:, None], forecast_days, axis=1)


def dollar_metrics(truth, predicted):
    """MAE and RMSE in dollars, over all forecast days and for each day."""
    truth = np.asarray(truth, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    if truth.shape != predicted.shape or truth.ndim != 2:
        raise ValueError(
            f"truth has shape {truth.shape} and predicted {predicted.shape}; "
            "both must be (samples, forecast days)")
    error = predicted - truth
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "mae_by_day": [float(v) for v in np.abs(error).mean(axis=0)],
        "rmse_by_day": [float(v) for v in np.sqrt((error ** 2).mean(axis=0))],
        "samples": int(truth.shape[0]),
        "forecast_days": int(truth.shape[1]),
    }
