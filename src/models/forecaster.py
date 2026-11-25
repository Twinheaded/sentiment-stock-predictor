"""Train and evaluate the price forecaster (P3, PHI-173).

Two functions, used by all three regression verbs in ``main.py`` and by
``tools/p3_regression.py``:

* ``train_forecaster`` trains the network. It is given training data and the
  data that early stopping and the learning-rate schedule watch.
* ``evaluate_forecaster`` scores a trained network on the test set, in
  dollars, next to the naive forecast.

``train_forecaster`` takes no test data, so no caller can let the test set
steer training (AUD-004, fixed in P3 Phase C). The callers pass the
validation set from ``src.data.loader.build_forecaster_data``.
"""
import random

import numpy as np

from src.evaluation.regression_metrics import (
    dollar_metrics,
    last_known_close,
    naive_forecast,
    to_dollars,
)


def set_seed(seed):
    """Seed Python, NumPy and TensorFlow, and make TensorFlow's ops repeatable."""
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    # Without this, some ops may run in a different order from run to run and
    # give slightly different numbers even with the same seed.
    tf.config.experimental.enable_op_determinism()


def settings_from_config(cfg, **overrides):
    """The training settings ``train_forecaster`` needs, read from the config."""
    settings = dict(
        n_layers=cfg.N_LAYERS,
        layer_size=cfg.LAYER_SIZE,
        layer_type=cfg.LAYER_TYPE,
        dropout_rate=cfg.DROPOUT_RATE,
        learning_rate=cfg.LEARNING_RATE,
        batch_size=cfg.BATCH_SIZE,
        epochs=cfg.EPOCHS,
        early_stopping=cfg.EARLY_STOPPING,
        patience=cfg.PATIENCE,
        seed=cfg.SEED,
    )
    unknown = set(overrides) - set(settings)
    if unknown:
        raise KeyError(f"unknown training setting(s): {sorted(unknown)}")
    settings.update(overrides)
    return settings


def train_forecaster(x_train, y_train, x_val, y_val, *, n_layers, layer_size,
                     layer_type, dropout_rate, learning_rate, batch_size,
                     epochs, early_stopping, patience, seed, verbose=1):
    """Train the forecaster. Returns ``(model, record)``.

    ``x_val`` / ``y_val`` are the VALIDATION set: what early stopping and
    the learning-rate schedule watch. Never pass test data here. ``record``
    holds the loss history and the epoch the kept weights come from.
    """
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    from src.models.regression import create_dl_model

    set_seed(seed)

    model = create_dl_model(
        n_layers=n_layers,
        layer_size=layer_size,
        layer_type=layer_type,
        input_shape=(x_train.shape[1], x_train.shape[2]),
        output_sequence_length=y_train.shape[1],
        learning_rate=learning_rate,
        dropout_rate=dropout_rate,
    )

    callbacks = []
    if early_stopping:
        callbacks.append(EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True))
    if learning_rate > 1e-6:
        callbacks.append(ReduceLROnPlateau(
            monitor="val_loss", factor=0.1, patience=3, verbose=1, min_lr=1e-7))

    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        # Batches are fed in time order, as this pipeline always has.
        shuffle=False,
        verbose=verbose,
    )

    val_loss = [float(v) for v in history.history["val_loss"]]
    record = {
        "seed": int(seed),
        "epochs_run": len(val_loss),
        # With early stopping the kept weights are the best epoch's. Without
        # it they are the last epoch's.
        "best_epoch": int(np.argmin(val_loss)) + 1,
        "kept_weights_from_epoch": (int(np.argmin(val_loss)) + 1
                                    if early_stopping else len(val_loss)),
        "loss": [float(v) for v in history.history["loss"]],
        "val_loss": val_loss,
        "val_mae_scaled": [float(v) for v in history.history["val_mae"]],
        "val_rmse_scaled": [float(v) for v in history.history["val_rmse"]],
    }
    return model, record


def evaluate_forecaster(model, x_test, y_test, feature_columns, close_scaler):
    """Score the model on the test set in dollars, next to the naive forecast."""
    truth = to_dollars(y_test, close_scaler)
    predicted = to_dollars(model.predict(x_test, verbose=0), close_scaler)
    naive = naive_forecast(
        last_known_close(x_test, feature_columns, close_scaler), truth.shape[1])
    return {
        "model": dollar_metrics(truth, predicted),
        "naive": dollar_metrics(truth, naive),
    }


def format_test_report(evaluation):
    """The test metrics as printed lines."""
    model, naive = evaluation["model"], evaluation["naive"]
    days = model["forecast_days"]
    lines = [
        f"Test set: {model['samples']} samples, {days} forecast days each. "
        "Errors in dollars.",
        f"  Model           MAE ${model['mae']:.2f}   RMSE ${model['rmse']:.2f}",
        f"  Naive forecast  MAE ${naive['mae']:.2f}   RMSE ${naive['rmse']:.2f}"
        "   (each day = the last known close)",
        "  MAE by forecast day:",
    ]
    for day in range(days):
        lines.append(
            f"    day {day + 1}: model ${model['mae_by_day'][day]:.2f}, "
            f"naive ${naive['mae_by_day'][day]:.2f}")
    return "\n".join(lines)


def forecaster_metrics(data, record=None, evaluation=None):
    """The numbers a forecaster run puts in its run log."""
    metrics = {
        "samples": {"train": len(data["X_train"]),
                    "validation": len(data["X_val"]),
                    "test": len(data["X_test"]),
                    "given_up_at_each_boundary": data["gap"]},
        "scaler_fit_rows": data["scaler_fit_rows"],
    }
    if record is not None:
        metrics["training"] = {
            "epochs_run": record["epochs_run"],
            "kept_weights_from_epoch": record["kept_weights_from_epoch"],
            "lowest_validation_loss": min(record["val_loss"]),
        }
    if evaluation is not None:
        metrics["test_dollars"] = evaluation["model"]
        metrics["naive_forecast_test_dollars"] = evaluation["naive"]
    return metrics


def describe_split(data):
    """One printed line saying how many samples each part holds."""
    return (f"Samples: {len(data['X_train'])} train / {len(data['X_val'])} "
            f"validation / {len(data['X_test'])} test "
            f"({data['gap']} given up at each boundary; scalers fit on the "
            f"first {data['scaler_fit_rows']} rows, the training rows)")
