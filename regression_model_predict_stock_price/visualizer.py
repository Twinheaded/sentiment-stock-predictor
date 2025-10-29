import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
import numpy as np
from datetime import timedelta
import pandas_ta as ta

def plot_candlestick_chart(df, ticker, n_days=1):
    """
    Displays a candlestick chart for the given stock data.
    """
    # ... (rest of the function remains the same)
    ohlc_aggregation = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last'
    }
    resampled_df = df.resample(f'{n_days}D').agg(ohlc_aggregation)
    resampled_df.dropna(inplace=True)
    mpf.plot(
        resampled_df,
        type='candle',
        style='yahoo',
        title=f'{ticker} Candlestick Chart ({n_days}-Day Period)',
        ylabel='Price ($)',
        volume=False
    )

def plot_price_distribution_boxplot(df, ticker, n_days=21):
    """
    Displays a boxplot showing the distribution of the 'Close' price.
    """
    # ... (rest of the function remains the same)
    close_prices = df['Close']
    num_windows = len(close_prices) // n_days
    trimmed_prices = close_prices[:num_windows * n_days]
    reshaped_prices = trimmed_prices.values.reshape(num_windows, n_days)
    boxplot_df = pd.DataFrame(reshaped_prices)
    plt.figure(figsize=(16, 8))
    boxplot_df.T.boxplot()
    plt.title(f'{ticker} Price Distribution ({n_days}-Day Rolling Window)')
    plt.xlabel('Window Period')
    plt.ylabel('Price ($)')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()

def plot_backtest_and_forecast(model, data, config, title_suffix=""):
    """
    Generates and plots the backtesting results and future forecast in a single chart.
    """
    print(f"--- Generating Combined Backtest & Forecast Plot{title_suffix} ---")
    plt.figure(figsize=(16, 8))

    # --- Backtest Calculations ---
    predictions_test_scaled = model.predict(data["X_test"])
    close_scaler = data['scalers']['Close']
    y_test_real = close_scaler.inverse_transform(data['y_test'])
    predictions_test_real = close_scaler.inverse_transform(predictions_test_scaled)

    # Check if the data processor provided the dates
    if "test_dates" in data and len(data['test_dates']) == len(y_test_real):
        backtest_dates = data['test_dates']
    else:
        print("Warning: 'test_dates' not found in data or length mismatch. Falling back to flawed index logic.")
        # Fallback to your old (likely incorrect) logic just in case
        test_start_index = len(data["X_train"]) + config.N_STEPS 
        test_end_index = test_start_index + len(y_test_real)
        backtest_dates = data['df'].index[test_start_index:test_end_index]

    # --- Forecast Calculations ---
    full_df = data['df'].copy()
    # Perform feature engineering on the full dataframe
    full_df['Return'] = full_df['Close'].pct_change()
    full_df.ta.sma(length=10, append=True, col_names=('SMA_10',))
    full_df.ta.ema(length=20, append=True, col_names=('EMA_20',))
    full_df.ta.rsi(length=14, append=True, col_names=('RSI_14',))
    full_df.ffill(inplace=True)
    full_df.dropna(inplace=True)

    # Scale feature columns
    for col in config.FEATURE_COLUMNS:
        full_df[col] = data['scalers'][col].transform(full_df[[col]])

    # Extract last sequence and predict future
    last_sequence_scaled = np.expand_dims(full_df[config.FEATURE_COLUMNS].tail(config.N_STEPS).values, axis=0)
    future_prediction_scaled = model.predict(last_sequence_scaled)
    future_prediction_real = close_scaler.inverse_transform(future_prediction_scaled)[0]

    # Generate future dates
    last_date = data['df'].index[-1]
    future_dates = [last_date + timedelta(days=x) for x in range(1, config.LOOKUP_STEP + 1)]


    # --- Plotting ---
    plt.title(f'Model Performance & Forecast for {config.TICKER}{title_suffix}')
    plt.xlabel('Date')
    plt.ylabel('Close Price USD ($)')

    # Plot historical data (last 100 days for context before backtest starts)
    plot_start_date = backtest_dates[0] - timedelta(days=100)
    historical_context = data['df']['Close'][plot_start_date:backtest_dates[0]]
    plt.plot(historical_context.index, historical_context.values, label='Historical Price (Context)')

    # Plot backtest actual vs predicted
    plt.plot(backtest_dates, y_test_real[:, 0], label='Actual Price (Test Set)')
    plt.plot(backtest_dates, predictions_test_real[:, 0], linestyle='--', label='Predicted Price (Test Set)')

    # Plot future forecast
    # Combine the last actual price with the forecast for a continuous line
    plot_forecast_dates = [backtest_dates[-1]] + future_dates
    plot_forecast_values = np.concatenate(([y_test_real[-1, 0]], future_prediction_real)) # Use last actual from test set
    plt.plot(plot_forecast_dates, plot_forecast_values, 'r-o', label=f'Forecasted Price (Next {config.LOOKUP_STEP} Days)')

    plt.legend()
    plt.grid(True)
    plt.show()

def plot_backtest_and_forecast_ensemble(dl_model, sarima_results, data, config):
    """
    Generates and plots the backtesting results (DL only) and future ensemble forecast.
    """
    print("--- Generating Combined Ensemble Backtest & Forecast Plot ---")
    plt.figure(figsize=(16, 8))
    close_scaler = data['scalers']['Close']

    # --- Backtest Calculations (DL Model Only) ---
    predictions_test_scaled = dl_model.predict(data["X_test"])
    y_test_real = close_scaler.inverse_transform(data['y_test'])
    predictions_test_real_dl = close_scaler.inverse_transform(predictions_test_scaled)

    # Check if the data processor provided the dates
    if "test_dates" in data and len(data['test_dates']) == len(y_test_real):
        backtest_dates = data['test_dates']
    else:
        print("Warning: 'test_dates' not found in data or length mismatch. Falling back to flawed index logic.")
        # Fallback to your old (likely incorrect) logic just in case
        test_start_index = len(data["X_train"]) + config.N_STEPS 
        test_end_index = test_start_index + len(y_test_real)
        backtest_dates = data['df'].index[test_start_index:test_end_index]


    # --- Forecast Calculations ---
    # DL model forecast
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
    future_dl_forecast_scaled = dl_model.predict(last_sequence_scaled)
    future_dl_forecast_real = close_scaler.inverse_transform(future_dl_forecast_scaled)[0]

    # SARIMA model forecast on residuals
    future_sarima_forecast = sarima_results.get_forecast(steps=config.LOOKUP_STEP).predicted_mean

    # Combine the forecasts
    ensemble_forecast = future_dl_forecast_real + future_sarima_forecast

    # Generate future dates
    last_date = data['df'].index[-1]
    future_dates = [last_date + timedelta(days=x) for x in range(1, config.LOOKUP_STEP + 1)]

    # --- Plotting ---
    plt.title(f'Ensemble Performance & Forecast for {config.TICKER}')
    
    # Check if the backtest_dates are actual dates or just indices
    is_date_axis = False
    if len(backtest_dates) > 0 and hasattr(backtest_dates[0], 'day'):
        # A simple check to see if the first element is date-like (e.g., has a .day attribute)
        is_date_axis = True

    plt.xlabel('Date' if is_date_axis else 'Test Sample Index')
    
    plt.ylabel('Close Price USD ($)')

    # Plot historical data context (adjusting based on date availability)
    try:
        plot_start_date = backtest_dates[0] - timedelta(days=100)
        historical_context = data['df']['Close'][plot_start_date:backtest_dates[0]]
        plt.plot(historical_context.index, historical_context.values, label='Historical Price (Context)')
        last_actual_for_forecast_continuity = data['df']['Close'][backtest_dates[-1]] # Get last actual from source df
    except: # Fallback if dates aren't aligned
        historical_context = data['df']['Close'].iloc[-100:-len(y_test_real)] # Show 100 days before test set start approx
        plt.plot(np.arange(-100, 0), historical_context.values, label='Historical Price (Context - Approx)')
        last_actual_for_forecast_continuity = data['df']['Close'].iloc[-1] # Use very last actual price


    # Plot backtest actual vs predicted (DL only)
    plt.plot(backtest_dates, y_test_real[:, 0], label='Actual Price (Test Set)')
    plt.plot(backtest_dates, predictions_test_real_dl[:, 0], linestyle='--', label='DL Predicted (Test Set)')

    # Plot future forecasts
    # Combine the last actual price with the forecasts for continuous lines
    
    # Use our new check to decide what the last point is
    last_backtest_point = backtest_dates[-1] if is_date_axis else len(backtest_dates) - 1
    plot_forecast_dates = [last_backtest_point] + future_dates
    plot_ensemble_values = np.concatenate(([last_actual_for_forecast_continuity], ensemble_forecast))
    plot_dl_only_values = np.concatenate(([last_actual_for_forecast_continuity], future_dl_forecast_real))

    plt.plot(plot_forecast_dates, plot_ensemble_values, 'r-o', label=f'Ensemble Forecast (Next {config.LOOKUP_STEP} Days)')
    plt.plot(plot_forecast_dates, plot_dl_only_values, 'g--x', label=f'DL Only Forecast (Next {config.LOOKUP_STEP} Days)')


    plt.legend()
    plt.grid(True)
    plt.show()