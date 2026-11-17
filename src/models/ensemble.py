import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
from datetime import timedelta
import pandas_ta as ta

from src.data.loader import load_and_process_data
from src.models.forecaster import (
    evaluate_forecaster,
    format_test_report,
    settings_from_config,
    train_forecaster,
)
from src.evaluation.visualization import plot_backtest_and_forecast_ensemble
from src.config.loader import load_config

config = load_config("regression")


def run_ensemble_prediction():
    """
    Trains an ensemble of a Deep Learning model and a SARIMA model,
    then generates and plots a combined backtest and future forecast.
    """
    print("--- Running Ensemble Prediction with statsmodels SARIMA ---")

    # 1. Load and process data
    # Note: Ensemble often uses split_by_date=False for SARIMA training on residuals
    # This might make the backtest plot dates non-sequential if shuffle=True
    use_split_by_date_for_ensemble = True # Set True if you prioritize sequential backtest plot dates
    print(f"Using split_by_date={use_split_by_date_for_ensemble} for ensemble data loading.")

    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        split_by_date=use_split_by_date_for_ensemble,
        shuffle=not use_split_by_date_for_ensemble
    )
    # 2. Create and train the Deep Learning model
    # AS FOUND (AUD-004): early stopping still watches the test set here.
    # P3 Phase B only makes the run measurable; Phase C removes the leak.
    print(f"Seed: {config.SEED}")
    dl_model, _ = train_forecaster(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"],
        **settings_from_config(
            config, shuffle=not use_split_by_date_for_ensemble))
    print("Deep Learning model trained.")
    # The network alone, scored on the test set. The SARIMA part is fitted on
    # training residuals and is never scored on the test set.
    print(format_test_report(evaluate_forecaster(
        dl_model, data["X_test"], data["y_test"],
        config.FEATURE_COLUMNS, data["scalers"]["Close"])))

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
    plot_backtest_and_forecast_ensemble(dl_model, sarima_results, data, config)