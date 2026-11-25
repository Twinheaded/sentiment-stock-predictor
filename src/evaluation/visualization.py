import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import timedelta
# Imported for its side effect: registers the `.ta` DataFrame accessor
# used below (df.ta.sma/ema/rsi). Not referenced by name -- do not remove.
import pandas_ta as ta

def next_weekdays(last_day, count):
    """The next ``count`` weekdays (Monday to Friday) after ``last_day``.

    These are the days a forecast is drawn on (AUD-017: they used to be the
    next calendar days, so forecasts landed on Saturdays and Sundays).
    Market holidays are not known here, so a holiday that falls on a
    weekday is still used.
    """
    start = pd.Timestamp(last_day).normalize() + pd.Timedelta(days=1)
    return list(pd.bdate_range(start=start, periods=count))


def forecast_line(df, future_dates, forecast_dollars):
    """The points of a forecast line: the last day of data at that day's
    close, then each forecast day at its forecast.

    The forecast is made from the last ``N_STEPS`` days of data, so the line
    has to start where the data ends. It used to start at the last test
    sample's first target day, a week earlier, and overlapped the backtest.
    """
    dates = [pd.Timestamp(df.index[-1])] + list(future_dates)
    values = np.concatenate(([float(df['Close'].iloc[-1])], forecast_dollars))
    return dates, values


def _save_and_show(save_path):
    """Save the current figure (when a path is given), show it, close it."""
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved: {save_path}")
    plt.show()
    plt.close()


def plot_backtest_and_forecast(model, data, config, title_suffix="", save_path=None):
    """
    Generates and plots the backtesting results and future forecast in a single chart.

    With ``save_path`` the chart is also saved to that file. Returns the
    forecast that was drawn: its dates (weekdays) and its values in dollars.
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

    # Future dates: the next weekdays after the last day of data (AUD-017)
    last_date = data['df'].index[-1]
    future_dates = next_weekdays(last_date, config.LOOKUP_STEP)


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

    # Plot future forecast. The line starts on the last day of data, at that
    # day's close, and runs through the forecast days.
    plot_forecast_dates, plot_forecast_values = forecast_line(
        data['df'], future_dates, future_prediction_real)
    plt.plot(plot_forecast_dates, plot_forecast_values, 'r-o', label=f'Forecasted Price (Next {config.LOOKUP_STEP} Days)')

    plt.legend()
    plt.grid(True)
    _save_and_show(save_path)
    return {
        "last_day_of_data": str(pd.Timestamp(last_date).date()),
        "forecast_dates": [str(day.date()) for day in future_dates],
        "forecast_dollars": [float(value) for value in future_prediction_real],
    }

def plot_backtest_and_forecast_ensemble(dl_model, sarima_results, data, config,
                                        save_path=None):
    """
    Generates and plots the backtesting results (DL only) and future ensemble forecast.

    With ``save_path`` the chart is also saved to that file. Returns the
    forecasts that were drawn: their dates (weekdays) and values in dollars.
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

    # Future dates: the next weekdays after the last day of data (AUD-017)
    last_date = data['df'].index[-1]
    future_dates = next_weekdays(last_date, config.LOOKUP_STEP)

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
    except: # Fallback if dates aren't aligned
        historical_context = data['df']['Close'].iloc[-100:-len(y_test_real)] # Show 100 days before test set start approx
        plt.plot(np.arange(-100, 0), historical_context.values, label='Historical Price (Context - Approx)')


    # Plot backtest actual vs predicted (DL only)
    plt.plot(backtest_dates, y_test_real[:, 0], label='Actual Price (Test Set)')
    plt.plot(backtest_dates, predictions_test_real_dl[:, 0], linestyle='--', label='DL Predicted (Test Set)')

    # Plot future forecasts. Both lines start on the last day of data, at
    # that day's close, and run through the forecast days.
    plot_forecast_dates, plot_ensemble_values = forecast_line(
        data['df'], future_dates, ensemble_forecast)
    _, plot_dl_only_values = forecast_line(
        data['df'], future_dates, future_dl_forecast_real)

    plt.plot(plot_forecast_dates, plot_ensemble_values, 'r-o', label=f'Ensemble Forecast (Next {config.LOOKUP_STEP} Days)')
    plt.plot(plot_forecast_dates, plot_dl_only_values, 'g--x', label=f'DL Only Forecast (Next {config.LOOKUP_STEP} Days)')


    plt.legend()
    plt.grid(True)
    _save_and_show(save_path)
    return {
        "last_day_of_data": str(pd.Timestamp(last_date).date()),
        "forecast_dates": [str(day.date()) for day in future_dates],
        "ensemble_forecast_dollars": [float(value) for value in ensemble_forecast],
        "network_forecast_dollars": [float(value) for value in future_dl_forecast_real],
        "sarima_correction_dollars": [float(value) for value in future_sarima_forecast],
    }
