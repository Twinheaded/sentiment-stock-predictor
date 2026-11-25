import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
from datetime import timedelta
import pandas_ta as ta

from src.data.loader import load_and_process_data
from src.models.forecaster import (
    describe_split,
    evaluate_forecaster,
    forecaster_metrics,
    format_test_report,
    settings_from_config,
    train_forecaster,
)
from src.evaluation.visualization import plot_backtest_and_forecast_ensemble
from src.config.loader import load_config

config = load_config("regression")


def run_ensemble_prediction(run=None):
    """
    Trains an ensemble of a Deep Learning model and a SARIMA model,
    then generates and plots a combined backtest and future forecast.

    ``run`` is the verb's run log (``src.run_log.RunLog``). When given, the
    numbers go into it and the plot is saved in its folder.
    """
    print("--- Running Ensemble Prediction with statsmodels SARIMA ---")

    # 1. Load and process data
    data = load_and_process_data(
        config.PRICE_FILE,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        test_size=config.TEST_SIZE,
        validation_size=config.VALIDATION_SIZE,
        split_leftover=config.SPLIT_LEFTOVER,
        price_repair=config.PRICE_REPAIR,
    )
    # 2. Create and train the Deep Learning model
    # Early stopping and the learning-rate schedule watch the validation set.
    print(f"Seed: {config.SEED}")
    print(describe_split(data))
    dl_model, record = train_forecaster(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"],
        **settings_from_config(config))
    print("Deep Learning model trained.")
    # The network alone, scored on the test set. The SARIMA part is fitted on
    # training residuals and is never scored on the test set.
    evaluation = evaluate_forecaster(
        dl_model, data["X_test"], data["y_test"],
        config.FEATURE_COLUMNS, data["scalers"]["Close"])
    print(format_test_report(evaluation))
    if run is not None:
        run.add_metrics(**forecaster_metrics(data, record, evaluation))

    # 3. Calculate residuals from the DL model's training predictions
    train_predictions_scaled = dl_model.predict(data["X_train"])
    close_scaler = data['scalers']['Close']

    y_train_real = close_scaler.inverse_transform(data["y_train"])
    train_predictions_real = close_scaler.inverse_transform(train_predictions_scaled)

    # Calculate residuals on the first predicted day
    residuals = (y_train_real[:, 0] - train_predictions_real[:, 0])

    # 4. Train the SARIMA model on the residuals
    print("Training SARIMA model on residuals...")
    sarima_model = SARIMAX(
        residuals,
        order=config.SARIMA_ORDER,
        seasonal_order=config.SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    sarima_results = sarima_model.fit(disp=False)
    print("SARIMA model trained.")
    print(sarima_results.summary())

    # 5. Plot the combined backtest (DL only) and future forecast (Ensemble vs DL)
    # The necessary forecast calculations are now inside the plotting function
    # Pass the trained DL model and SARIMA results to the plotting function
    forecast = plot_backtest_and_forecast_ensemble(
        dl_model, sarima_results, data, config,
        save_path=run.plot_path("ensemble_backtest_and_forecast.png") if run else None)
    if run is not None:
        run.add_metrics(
            forecast=forecast,
            sarima={"order": config.SARIMA_ORDER,
                    "seasonal_order": config.SARIMA_SEASONAL_ORDER,
                    "fitted_on": "the network's training residuals, first forecast day",
                    "residuals": len(residuals),
                    "aic": float(sarima_results.aic)})
