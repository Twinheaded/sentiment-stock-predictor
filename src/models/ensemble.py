import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
from datetime import timedelta
import pandas_ta as ta

from src.data.loader import load_and_process_data
from src.models.regression import create_dl_model
from src.evaluation.visualization import plot_backtest_and_forecast_ensemble
from src.config.loader import load_config

# Keras callbacks (might be useful here too)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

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
    n_features = data["X_train"].shape[2]

    # 2. Create and train the Deep Learning model
    dl_model = create_dl_model(
        n_layers=config.N_LAYERS,
        layer_size=config.LAYER_SIZE,
        layer_type=config.LAYER_TYPE,
        input_shape=(data["X_train"].shape[1], n_features),
        output_sequence_length=config.LOOKUP_STEP,
        learning_rate=config.LEARNING_RATE,
        dropout_rate=config.DROPOUT_RATE
    )

    # Add Callbacks for DL training
    callbacks = []
    if config.EARLY_STOPPING:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=config.PATIENCE, restore_best_weights=True))
    if config.LEARNING_RATE > 1e-6:
        callbacks.append(ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=3, verbose=1, min_lr=1e-7))

    history = dl_model.fit(
        data["X_train"], data["y_train"],
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(data["X_test"], data["y_test"]),
        callbacks=callbacks,
        shuffle=not use_split_by_date_for_ensemble,
        verbose=1
    )
    print("Deep Learning model trained.")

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