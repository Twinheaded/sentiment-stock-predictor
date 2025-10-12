import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
from datetime import timedelta
import pandas_ta as ta

from data_processor import load_and_process_data
from model_builder import create_dl_model
import config

def run_ensemble_prediction():
    """
    Trains an ensemble of a Deep Learning model and a SARIMA model (from statsmodels),
    then generates and plots a future forecast.
    """
    print("--- Running Ensemble Prediction with statsmodels SARIMA ---")
    
    # 1. Load and process data
    data = load_and_process_data(
        config.TICKER,
        config.START_DATE,
        config.END_DATE,
        n_steps=config.N_STEPS,
        feature_columns=config.FEATURE_COLUMNS,
        lookup_step=config.LOOKUP_STEP,
        split_by_date=False  # Use random split to train SARIMA on more diverse residuals
    )
    n_features = data["X_train"].shape[2]

    # 2. Create and train the Deep Learning model
    dl_model = create_dl_model(
        n_layers=config.N_LAYERS,
        layer_size=config.LAYER_SIZE,
        layer_type=config.LAYER_TYPE,
        input_shape=(data["X_train"].shape[1], n_features),
        output_sequence_length=config.LOOKUP_STEP
    )
    history = dl_model.fit(
        data["X_train"], data["y_train"],
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(data["X_test"], data["y_test"]),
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
    # Parameters are now loaded from the config file for easy experimentation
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

    # 5. Make future forecasts
    # First, get the last sequence from the full dataset to forecast with the DL model
    full_df = data['df'].copy()
    
    full_df['Return'] = full_df['Close'].pct_change()
    full_df.ta.sma(length=10, append=True, col_names=('SMA_10',))
    full_df.ta.ema(length=20, append=True, col_names=('EMA_20',))
    full_df.ta.rsi(length=14, append=True, col_names=('RSI_14',))
    
    full_df.ffill(inplace=True)
    full_df.dropna(inplace=True)    
    
    for col in config.FEATURE_COLUMNS:
        full_df[col] = data['scalers'][col].transform(full_df[[col]])
    last_sequence_scaled = np.expand_dims(full_df[config.FEATURE_COLUMNS].tail(config.N_STEPS).values, axis=0)

    # DL model forecast
    future_dl_forecast_scaled = dl_model.predict(last_sequence_scaled)
    future_dl_forecast_real = close_scaler.inverse_transform(future_dl_forecast_scaled)[0]

    # SARIMA model forecast on residuals
    future_sarima_forecast = sarima_results.get_forecast(steps=config.LOOKUP_STEP).predicted_mean
    
    # Combine the forecasts
    ensemble_forecast = future_dl_forecast_real + future_sarima_forecast
    
    # 6. Plot the results
    last_date = data['df'].index[-1]
    future_dates = [last_date + timedelta(days=x) for x in range(1, config.LOOKUP_STEP + 1)]
    historical_data = data['df']['Close'].iloc[-100:]

    plt.figure(figsize=(16, 8))
    plt.title(f'Ensemble (DL + SARIMA) Forecast: Next {config.LOOKUP_STEP} Days for {config.TICKER}')
    plt.xlabel('Date')
    plt.ylabel('Close Price AUD ($)')
    plt.plot(historical_data.index, historical_data.values, label='Historical Price')
    plt.plot(future_dates, ensemble_forecast, 'r-o', label=f'Ensemble Forecast')
    plt.plot(future_dates, future_dl_forecast_real, 'g--x', label=f'DL Model Forecast Only')
    plt.legend()
    plt.grid(True)
    plt.show()